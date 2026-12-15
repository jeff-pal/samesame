"""The admissions generator: deterministic, crosswalk, planted traps."""

from samesame.generator import ALL_TAGS, HOUSEHOLD_DOMAINS, OLD_SCHOOL_DOMAINS, SCHOOL_DOMAINS, generate, \
    load_batch, load_truth
from samesame.normalize import clean
from samesame.models import Record


def test_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate(a, seed=3, n_people=120, batches=3); generate(b, seed=3, n_people=120, batches=3)
    for name in ["registry.jsonl", "batch_02.jsonl", "batch_03.jsonl", "truth.json"]:
        assert (a / name).read_text() == (b / name).read_text()


def test_registry_crosswalk(small_data):
    registry, _ = load_batch(small_data, 2)
    assert all(r.known_ids.get("crm") == r.source_id for r in registry)
    assert any("legacy_sis" in r.known_ids for r in registry)
    assert not all("legacy_sis" in r.known_ids for r in registry)


def test_ids_are_seven_digits_and_unique_per_system(small_data):
    registry, _ = load_batch(small_data, 2)
    for system in ("crm", "common_app", "test_scores", "legacy_sis"):
        ids = [r.known_ids[system] for r in registry if system in r.known_ids]
        assert ids and len(ids) == len(set(ids))
        assert all(len(i) == 7 and i.isdigit() for i in ids)


def test_id_collisions_planted(small_data):
    registry, rows = load_batch(small_data, 2)
    truth = load_truth(small_data)
    crm = {r.known_ids["crm"]: truth[r.record_id].person_id for r in registry}
    hits = [r for r in rows if "id_collision" in truth[r.record_id].damage]
    assert len(hits) >= 3
    assert all(crm[r.source_id] != truth[r.record_id].person_id for r in hits)
    own = {truth[r.record_id].person_id: r for r in registry}
    assert all("legacy_sis" not in own[truth[r.record_id].person_id].known_ids for r in hits)


def test_parent_child_are_different_people(small_data):
    truth = load_truth(small_data)
    kids = [k for k, t in truth.items() if "parent_child" in t.damage and k.startswith("b")]
    assert kids and all("new_applicant" in truth[k].damage for k in kids)


def test_ring(small_data):
    _, rows = load_batch(small_data, 5)
    truth = load_truth(small_data)
    ring = [r for r in rows if truth[r.record_id].ring_id == "ring-1"]
    assert len(ring) == 12
    assert len({r.phone for r in ring}) == 1 and all(r.birth_date is None for r in ring)
    assert len({r.postal_code for r in ring}) == 1
    assert len({r.email.split("@")[1] for r in ring}) == 1
    assert len({truth[r.record_id].person_id for r in ring}) == 12
    assert all("ghost_ring" in truth[r.record_id].damage for r in ring)


def test_no_ssn_or_race_fields():
    assert not {"ssn", "race", "ethnicity"} & set(Record.model_fields)


def test_only_known_damage_tags(small_data):
    truth = load_truth(small_data)
    used = {tag for t in truth.values() for tag in t.damage}
    assert used <= ALL_TAGS


def test_batch_sources_and_ids(small_data):
    registry, rows = load_batch(small_data, 2)
    assert registry[0].record_id == "r-0001" and rows[0].record_id == "b2-0001"
    assert all(r.source_system == "crm" for r in registry)
    assert all(r.source_system == "legacy_sis" for r in rows)
    _, rows5 = load_batch(small_data, 5)
    assert all(r.source_system == "events" for r in rows5)


NEW_TAGS = {"moved", "level_changed", "email_old", "email_shared"}


def test_new_contact_and_level_tags_are_known_and_occur(small_data):
    truth = load_truth(small_data)
    assert NEW_TAGS <= ALL_TAGS
    used = {tag for k, t in truth.items() if k.startswith("b") for tag in t.damage}
    assert NEW_TAGS <= used


def _rows_with(small_data, tag):
    truth = load_truth(small_data)
    registry, _ = load_batch(small_data, 2)
    own = {truth[r.record_id].person_id: r for r in registry}
    out = []
    for n in (2, 3, 4, 5):
        _, rows = load_batch(small_data, n)
        out += [(r, own.get(truth[r.record_id].person_id)) for r in rows if tag in truth[r.record_id].damage]
    return out


def test_level_changed_rows_are_alums_back_for_grad_school(small_data):
    pairs = _rows_with(small_data, "level_changed")
    assert pairs
    for row, reg in pairs:
        assert reg is not None                      # a true match: the person is in the registry
        assert row.source_system != "legacy_sis"    # the old SIS predates the alum's return
        assert row.level == "graduate" and reg.level == "undergraduate"
        assert row.birth_date in (None, reg.birth_date) or row.birth_date.year == reg.birth_date.year


def test_moved_rows_change_phone_zip_and_email_together(small_data):
    pairs = _rows_with(small_data, "moved")
    assert pairs
    for row, reg in pairs:
        assert reg is not None                      # only people in the registry can move
        assert row.phone and row.phone != reg.phone
        assert row.postal_code != reg.postal_code
        assert row.email and row.email != reg.email


def test_old_and_household_emails(small_data):
    old = [row for row, _ in _rows_with(small_data, "email_old")]
    assert old and all(row.source_system == "legacy_sis" for row in old)
    assert all(row.email.split("@")[1] in OLD_SCHOOL_DOMAINS + SCHOOL_DOMAINS for row in old)
    truth = load_truth(small_data)
    registry, _ = load_batch(small_data, 2)
    registry_emails = {r.email for r in registry}
    shared = _rows_with(small_data, "email_shared")
    assert shared
    for row, reg in shared:
        tags = truth[row.record_id].damage
        if "twin" in tags and row.email == reg.email:   # one email for both twins, as in the registry
            assert sum(r.email == row.email for r in registry) == 2
        elif "parent_child" in tags:    # the alum parent's own address
            assert row.email in registry_emails
        else:                           # a household address without the applicant's first name
            local, _, domain = row.email.partition("@")
            assert domain in HOUSEHOLD_DOMAINS
            if reg is not None:         # (the row's own name may be damaged or written family name first)
                assert clean(reg.first_name).replace(" ", "") not in local


def test_large_registry_finishes(tmp_path):
    """Phone numbers come from 555-0100..0199 blocks; 2500 people need more than 36 area codes."""
    summary = generate(tmp_path, n_people=2500, batches=5)
    assert summary["registry_rows"] >= 2500


def test_phone_space_exhausted_is_a_clear_error():
    import random
    import pytest
    from samesame.generator import AdmissionsGenerator
    g = AdmissionsGenerator(seed=1, n_people=20)
    g._used_phones = {f"({a}) 555-01{n:02d}" for a in g.area_codes() for n in range(100)}
    with pytest.raises(ValueError, match="phone"):
        g._phone(random.Random(0))


def test_tiny_registry_does_not_crash(tmp_path):
    """Fewer eligible people than planted ID collisions: plant what fits."""
    generate(tmp_path, n_people=12, batches=3)
    assert (tmp_path / "batch_03.jsonl").exists()
