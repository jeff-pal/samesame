"""Ring detection: ghost applicants who share contact details form one large group."""

from datetime import date

import pytest
from typer.testing import CliRunner

from samesame.cli import app
from samesame.generator import generate, load_batch, load_truth
from samesame.models import Action, Decision, Record
from samesame.rings import (UnionFind, check_options, contact_keys, find_rings, fs_decisions,
                               ring_metrics)


def rec(rid, first, last, dob=None, phone=None, zip_=None, email=None, system="events"):
    return Record(record_id=rid, source_system=system, first_name=first, last_name=last,
                  birth_date=date.fromisoformat(dob) if dob else None, phone=phone, postal_code=zip_,
                  email=email, level="undergraduate", entry_term="Fall 2026", program="BS Biology")


@pytest.fixture(scope="module")
def course_data(tmp_path_factory):
    """The course's data set (seed 42, 600 people), regenerated in a temp dir so data/ is never touched."""
    d = tmp_path_factory.mktemp("course")
    generate(d, seed=42, n_people=600, batches=5)
    return d


@pytest.fixture(params=["small", "course"])
def any_data(request, small_data, course_data):
    return small_data if request.param == "small" else course_data


# --- union-find ---

def test_union_find_basics():
    uf = UnionFind()
    for x in "abcde":
        uf.find(x)
    uf.union("a", "b")
    uf.union("c", "d")
    uf.union("b", "d")
    assert uf.find("a") == uf.find("c")
    assert uf.find("e") != uf.find("a")
    groups = sorted(sorted(g) for g in uf.groups().values())
    assert groups == [["a", "b", "c", "d"], ["e"]]


def test_union_find_path_compression():
    uf = UnionFind()
    for a, b in [("a", "b"), ("b", "c"), ("c", "d")]:
        uf.union(a, b)
    root = uf.find("a")
    assert all(uf.parent[x] == root for x in "abcd")


# --- keys ---

def test_contact_keys_normalize_and_skip_empties():
    r = rec("b5-1", "Ana", "Ruiz", phone="+1 (646) 555-0166", zip_=" 10027 ", email=" Ana.Ruiz@Mail.com ")
    assert contact_keys(r, ("phone", "zip", "email")) == [
        ("phone", "6465550166"), ("zip", "10027"), ("email", "ana.ruiz@mail.com")]
    blank = rec("b5-2", "Bo", "Li", phone="", zip_="  ", email=None)
    assert contact_keys(blank, ("phone", "zip", "email")) == []


def test_contact_keys_unknown_key():
    with pytest.raises(ValueError):
        contact_keys(rec("b5-1", "Ana", "Ruiz"), ("ssn",))


def test_rows_without_keys_form_no_edges():
    rows = [rec(f"b5-{i}", f"First{i}", "Doe", phone="") for i in range(6)]
    report = find_rings([], rows, min_people=2, decisions=[])
    assert report.components == [] and report.flagged_rows == []


# --- people, not rows ---

def link(rid, master):
    return Decision(record_id=rid, action=Action.LINK, master_id=master)


def leave(rid, action=Action.REVIEW):
    return Decision(record_id=rid, action=action)


def test_typo_duplicate_linked_by_matcher_counts_once():
    """The registry row and its typo'd batch duplicate share a phone; the matcher linked them."""
    r = rec("r-1", "Jonathan", "Meyer", "2007-03-01", phone="6175550101", system="crm")
    b = rec("b5-1", "Jonathon", "Meyr", None, phone="617-555-0101")
    [comp] = find_rings([r], [b], min_people=2, decisions=[link("b5-1", "r-1")]).components
    assert comp.people == 1 and not comp.flagged


def test_duplicate_left_as_review_counts_twice():
    """Documented limit: a duplicate the matcher did not link counts as its own person."""
    r = rec("r-1", "Jonathan", "Meyer", "2007-03-01", phone="6175550101", system="crm")
    b = rec("b5-1", "Jonathon", "Meyr", None, phone="617-555-0101")
    [comp] = find_rings([r], [b], min_people=2, decisions=[leave("b5-1")]).components
    assert comp.people == 2 and comp.flagged


def test_link_outside_the_component_counts_as_own_person():
    r1 = rec("r-1", "Ana", "Ruiz", "2007-01-01", phone="6175550101", system="crm")
    r2 = rec("r-2", "Ana", "Ruiz", "2007-01-01", phone="6175550999", system="crm")
    b = rec("b5-1", "Ana", "Ruiz", None, phone="6175550101")
    [comp] = find_rings([r1, r2], [b], min_people=2, decisions=[link("b5-1", "r-2")]).components
    assert sorted(comp.rows) == ["b5-1", "r-1"] and comp.people == 2


def test_chain_across_keys_counts_one_person_once():
    """A-B share a phone, B-C share a ZIP. B is a registry row and C its linked batch duplicate."""
    a = rec("b5-1", "Maria", "Lopez", "2007-03-01", phone="6175550101")
    b = rec("r-1", "José", "Ortiz", "2006-05-02", phone="617-555-0101", zip_="02139", system="crm")
    c = rec("b5-2", "Joe", "Ortiz", None, zip_="02139")
    d = [leave("b5-1", Action.NEW), link("b5-2", "r-1")]
    report = find_rings([b], [a, c], keys=("phone", "zip"), min_people=2, decisions=d)
    [comp] = report.components
    assert sorted(comp.rows) == ["b5-1", "b5-2", "r-1"]
    assert comp.people == 2
    assert comp.batch_rows == ["b5-1", "b5-2"]
    assert set(comp.keys_shared) == {("phone", "6175550101"), ("zip", "02139")}
    assert comp.flagged and report.flagged_rows == ["b5-1", "b5-2"]


def test_reason_names_the_most_shared_key():
    rows = [rec(f"b5-{i}", f"First{i}", "Doe", phone="6465550166", zip_="10027" if i < 2 else f"1000{i}")
            for i in range(5)]
    [comp] = find_rings([], rows, keys=("zip", "phone"), decisions=[]).components
    assert comp.keys_shared[0] == ("phone", "6465550166")
    assert comp.reason == "shares phone (646) 555-0166 with 4 other applicants in this batch"


def test_reason_counts_batch_rows_holding_the_named_key():
    """A chain: 3 batch rows share one phone, 2 more hang on by ZIP. The phone is shared with 2, not 4."""
    rows = [rec(f"b5-{i}", f"First{i}", "Doe", phone="6465550166", zip_=f"1000{i}") for i in range(3)]
    rows += [rec("b5-3", "First3", "Doe", phone="2125550100", zip_="10002"),
             rec("b5-4", "First4", "Doe", phone="2125550100", zip_="10002")]
    [comp] = find_rings([], rows, keys=("phone", "zip"), decisions=[]).components
    assert comp.keys_shared[0] == ("phone", "6465550166") and len(comp.batch_rows) == 5
    assert comp.reason == "shares phone (646) 555-0166 with 2 other applicants in this batch"


def test_reason_says_applicant_for_one():
    rows = [rec("b5-0", "Ann", "Doe", phone="6465550166", zip_="10001"),
            rec("b5-1", "Bea", "Roe", phone="6465550166", zip_="10002"),
            rec("b5-2", "Cy", "Poe", phone="2125550100", zip_="10002")]
    [comp] = find_rings([], rows, keys=("phone", "zip"), min_people=2, decisions=[]).components
    assert comp.reason.endswith("with 1 other applicant in this batch")


def test_reason_with_no_other_batch_row_names_the_registry():
    reg = [rec("r-1", "Ann", "Doe", zip_="60760"), rec("r-2", "Bea", "Roe", zip_="60760")]
    [comp] = find_rings(reg, [rec("b5-1", "Cy", "Poe", zip_="60760")], keys=("zip",), min_people=2,
                        decisions=[]).components
    assert comp.reason == "shares zip 60760 with 2 applicants already in the registry"


def test_check_options_normalizes_and_rejects():
    assert check_options(["zip", "phone", "zip"], 5) == ("phone", "zip")   # KEYS order, no repeats
    for keys, n in [((), 5), (("device",), 5), (("phone",), 1), (("phone",), 51)]:
        with pytest.raises(ValueError):
            check_options(keys, n)


def test_registry_only_component_is_not_flagged():
    rows = [rec(f"r-{i}", f"First{i}", "Doe", phone="6175550101", system="crm") for i in range(6)]
    report = find_rings(rows, [], min_people=5, decisions=[])
    [comp] = report.components
    assert comp.people == 6 and not comp.flagged and report.flagged_rows == [] and comp.reason == ""


@pytest.mark.parametrize("bad", [1, 0, 51])
def test_min_people_validation(bad):
    with pytest.raises(ValueError):
        find_rings([], [], min_people=bad, decisions=[])


def test_unknown_key_in_find_rings():
    with pytest.raises(ValueError):
        find_rings([], [], keys=("device",), decisions=[])


# --- on generated data (fs decisions computed once per data set and batch) ---

_FS: dict = {}


def load(data, n):
    registry, batch = load_batch(data, n)
    if (data, n) not in _FS:
        _FS[(data, n)] = fs_decisions(registry, batch)
    return registry, batch, _FS[(data, n)]


def test_batch5_phone_flags_exactly_the_ring(any_data):
    registry, batch, d = load(any_data, 5)
    truth = load_truth(any_data)
    report = find_rings(registry, batch, decisions=d)
    ring = sorted(r.record_id for r in batch if truth[r.record_id].ring_id == "ring-1")
    assert len(ring) == 12
    assert sorted(report.flagged_rows) == ring
    m = ring_metrics(report, truth)
    assert m == {"ring_rows_true": 12, "flagged": 12, "true_positives": 12, "precision": 1.0, "recall": 1.0}
    # every other phone group is a household-sized one
    assert max(c.people for c in report.components if not c.flagged) <= 3


def test_default_decisions_are_fs(small_data):
    registry, batch, d = load(small_data, 5)
    assert find_rings(registry, batch) == find_rings(registry, batch, decisions=d)


def test_batch2_flags_nothing(any_data):
    registry, batch, d = load(any_data, 2)
    report = find_rings(registry, batch, decisions=d)
    assert report.flagged_rows == []
    m = ring_metrics(report, load_truth(any_data))
    assert m["ring_rows_true"] == 0 and m["flagged"] == 0
    assert m["precision"] is None and m["recall"] is None


def test_zip_only_isolates_the_ring_and_email_only_flags_nothing(any_data):
    registry, batch, d = load(any_data, 5)
    truth = load_truth(any_data)
    m = ring_metrics(find_rings(registry, batch, keys=("zip",), decisions=d), truth)
    assert (m["precision"], m["recall"]) == (1.0, 1.0)
    assert find_rings(registry, batch, keys=("email",), decisions=d).flagged_rows == []


def test_params_recorded(small_data):
    registry, batch, d = load(small_data, 5)
    report = find_rings(registry, batch, keys=("phone", "zip"), min_people=6, decisions=d)
    assert report.params == {"keys": ["phone", "zip"], "min_people": 6}


# --- CLI ---

def invoke(*args):
    return CliRunner().invoke(app, list(args))


def test_cli_rings_batch5(small_data):
    res = invoke("rings", "--batch", "5", "--data", str(small_data))
    assert res.exit_code == 0, res.output
    assert "12 rows flagged" in res.output
    assert "precision 1.000" in res.output and "recall 1.000" in res.output


def test_cli_rings_batch2_day_alias(small_data):
    res = invoke("rings", "--day", "2", "--data", str(small_data), "--keys", "phone,zip")
    assert res.exit_code == 0, res.output
    assert "0 rows flagged" in res.output


def test_cli_rings_bad_input(small_data):
    res = invoke("rings", "--batch", "5", "--data", str(small_data), "--min-people", "1")
    assert res.exit_code != 0 and "min_people must be between 2 and 50" in res.output   # check_options' words
    res = invoke("rings", "--batch", "5", "--data", str(small_data), "--keys", "device")
    assert res.exit_code != 0 and "device" in res.output
    res = invoke("rings", "--batch", "9", "--data", str(small_data))
    assert res.exit_code != 0 and "batch_09" in res.output
