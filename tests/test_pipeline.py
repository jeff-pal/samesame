"""Unit tests for the cheap stages: generate, standardize, block, compare."""

from datetime import date

import pytest

from samesame.models import Record
from samesame.normalize import clean, email_local, norm_email, norm_phone, parse_program, phonetic


def rec(**kw) -> Record:
    base = dict(record_id="x", source_system="crm", first_name="Mathew", last_name="Smith",
                birth_date=date(2013, 4, 5), level="undergraduate", entry_term="Fall 2025",
                program="BS Computer Science")
    return Record(**{**base, **kw})


def test_truth_covers_every_row_and_ids_are_unique():
    from samesame.generator import AdmissionsGenerator
    g = AdmissionsGenerator(seed=1, n_people=200)
    registry, truth = g.registry()
    rows, t2 = g.batch(2)
    truth.update(t2)
    assert all(r.record_id in truth for r in registry + rows)
    ids = [r.source_id for r in registry]
    assert len(ids) == len(set(ids))


def _program_variants():
    from samesame.generator import PROGRAMS
    return [(p.name, v) for p in PROGRAMS for v in p.variants]


@pytest.mark.parametrize("canonical,variant", _program_variants())
def test_generator_program_variants_parse_to_canonical(canonical, variant):
    assert parse_program(variant).key() == parse_program(canonical).key()


def test_generator_program_codes_are_legacy_codes():
    from samesame.generator import PROGRAMS
    from samesame.normalize import LEGACY_CODE
    assert all(LEGACY_CODE.match(p.code) for p in PROGRAMS)


def test_mech_eng_is_engineering_and_filler_words_drop():
    assert parse_program("BS Mech Eng").field == "mechanical engineering"
    assert parse_program("BA Eng").field == "english"
    assert parse_program("Bachelor of Science in Biology").field == "biology"


@pytest.mark.parametrize("text,expected", [
    ("MBA (Full-Time)", ("mba", "business administration", "full time")),
    ("MBA FT", ("mba", "business administration", "full time")),
    ("Master of Business Administration - Part Time", ("mba", "business administration", "part time")),
    ("BS Computer Science", ("bs", "computer science", None)),
    ("B.S. Comp Sci", ("bs", "computer science", None)),
    ("MS Finance", ("ms", "finance", None)),
])
def test_parse_program(text, expected):
    p = parse_program(text)
    assert (p.degree, p.field, p.format) == expected


def test_legacy_code_is_opaque():
    assert parse_program("GR-MBA-FT").is_code


def test_email_and_phone_normalization():
    assert norm_email(" Maria.Lopez+apps@Gmail.com ") == "maria.lopez@gmail.com"
    assert email_local("maria.lopez98@gmail.com") == "marialopez"
    assert norm_phone("+1 (617) 555-0142") == "6175550142"
    assert norm_email(None) == "" and norm_phone(None) == ""


def test_one_line_uses_us_date():
    r = Record(record_id="x", source_system="crm", first_name="Ana", last_name="Diaz",
               birth_date=date(2007, 3, 4), level="undergraduate", entry_term="Fall 2025",
               program="BS Biology")
    assert "03/04/2007" in r.one_line()


def test_clean_and_phonetic():
    assert clean("  José O'Brien ") == "jose obrien"
    assert phonetic("Mathew") == phonetic("Matheu")


def test_swapped_names_are_detected():
    from samesame.features import compare
    f = compare(rec(first_name="Smith", last_name="Mathew"), rec())
    assert f["swapped"] == 1 and f["first_exact"] == 1


def test_one_shared_name_part_is_not_a_swap():
    from samesame.features import compare
    # "Thomas Anderson" vs "Natalie Thomas": only one crossed part agrees
    f = compare(rec(first_name="Thomas", last_name="Anderson"), rec(first_name="Natalie", last_name="Thomas"))
    assert f["swapped"] == 0


def test_dob_day_month_swap():
    from samesame.features import compare
    f = compare(rec(birth_date=date(2013, 5, 4)), rec())
    assert f["dob"] == "day_month_swapped"


def test_blocking_survives_a_phonetic_spelling():
    from samesame.blocking import BlockIndex
    index = BlockIndex([rec(record_id="m1")])
    assert index.candidates(rec(first_name="Matheu", email=None, phone=None))


def test_missing_contact_fields_dont_crash():
    from samesame.blocking import block_keys
    from samesame.features import compare
    a = rec(email=None, phone=None, postal_code=None, birth_date=None)
    f = compare(a, rec())
    assert (f["email"], f["phone"], f["postal"], f["dob"]) == ("missing",) * 4
    assert f["dob_gap_years"] is None
    assert block_keys(a)


def test_email_levels():
    from samesame.features import compare
    f = compare(rec(email="maria.lopez98@gmail.com"), rec(email="marialopez@uni.edu"))
    assert f["email"] == "same_local"
    assert compare(rec(email="a.b@x.com"), rec(email="A.B@x.com"))["email"] == "eq"
    assert compare(rec(email="abc@x.com"), rec(email="xyz@x.com"))["email"] == "diff"


def test_phone_and_postal_levels():
    from samesame.features import compare
    f = compare(rec(phone="(617) 555-0142", postal_code="02134"), rec(phone="+1 617 555 0142", postal_code="02135"))
    assert (f["phone"], f["postal"]) == ("eq", "diff")


def test_hyphenated_last_name():
    from samesame.features import compare
    assert compare(rec(last_name="Smith Richards"), rec(last_name="Smith-Richards"))["last_sim"] >= 0.95
    assert compare(rec(last_name="Smith"), rec(last_name="Smith-Richards"))["last_sim"] >= 0.95


def test_family_name_first_is_swapped():
    from samesame.features import compare
    f = compare(rec(first_name="Zhang", last_name="Wei"), rec(first_name="Wei", last_name="Zhang"))
    assert f["swapped"] == 1


def test_program_levels():
    from samesame.features import compare
    def lv(a, b):
        return compare(rec(program=a), rec(program=b))["program"]
    assert lv("BS Comp Sci", "B.S. Computer Science") == "same"
    assert lv("MBA FT", "MBA Part-Time") == "same_field"
    assert lv("BS Biology", "BA Biology") == "diff"
    assert lv("MS Finance", "MBA") == "same_level"
    assert lv("BS Biology", "MS Finance") == "diff"
    assert lv("GR-MBA-FT", "MBA") == "unreadable_code"


def test_level_term_and_dob_gap():
    from samesame.features import compare
    f = compare(rec(level="graduate", birth_date=date(2000, 1, 1)), rec(birth_date=date(2002, 6, 1)))
    assert (f["level_eq"], f["term_eq"], f["dob_gap_years"]) == (0, 1, 2)


def test_block_keys_shape():
    from samesame.blocking import block_keys
    k = block_keys(rec(last_name="Smith-Richards", email="ab.cd1@x.com", phone="617-555-0142"))
    assert {"pre|smi|2013", "em|abcd", "tel|5550142"} <= k
    assert any(x.startswith("ph|") for x in k)
    assert "em|ab" not in block_keys(rec(email="ab@x.com"))


@pytest.mark.parametrize("fx", ["batch2", "batch5"])
def test_blocking_recall_is_high(fx, request):
    from samesame.evaluate import blocking_recall
    registry, rows, truth = request.getfixturevalue(fx)
    assert blocking_recall(registry, rows, truth) >= 0.97


def test_email_handle_built_from_the_name_is_weak():
    from samesame.features import compare
    a = rec(first_name="Ethan", last_name="Haddad", email="ethanhaddad44@home.example.net")
    b = rec(first_name="Ethan", last_name="Haddad", email="ethan_haddad07@post.example.org")
    assert compare(a, b)["email"] == "name_only"         # two Ethan Haddads write that too
    # a twin's household address names the other twin: still built from the family name
    twin = rec(first_name="Chloe", last_name="Johnson-Lee", email="nicholasjohnsonlee75@post.example.org")
    nick = rec(first_name="Nick", last_name="Johnson-Lee", email="nicholas.johnsonlee@alumni.example.edu")
    assert compare(nick, twin)["email"] == "name_only"


def test_blocking_recall_does_not_credit_a_reused_id():
    """An old-SIS row whose id equals someone else's CRM id is not 'found by ID'."""
    from samesame.evaluate import blocking_recall
    from samesame.models import Truth
    ana = rec(record_id="r-1", first_name="Ana", last_name="Silva", source_id="1234567",
              known_ids={"crm": "1234567"})
    bo = rec(record_id="r-2", first_name="Bo", last_name="Zhang", birth_date=date(2001, 1, 1),
             source_id="7654321", known_ids={"crm": "7654321"})
    # Bo's old-SIS row reuses Ana's number; nothing else about it blocks with Bo's record
    row = rec(record_id="b2-1", source_system="legacy_sis", source_id="1234567", first_name="Quentin",
              last_name="Ferreira-Okonkwo", birth_date=date(1990, 9, 9), program="MBA (Full-Time)")
    truth = {"r-1": Truth(person_id="P1", damage=[]), "r-2": Truth(person_id="P2", damage=[]),
             "b2-1": Truth(person_id="P2", damage=["id_collision"])}
    assert blocking_recall([ana, bo], [row], truth) == 0.0
    # the same id in the right system for the right person is a hit
    ok = row.model_copy(update={"record_id": "b2-2", "source_system": "crm", "source_id": "7654321"})
    truth["b2-2"] = Truth(person_id="P2", damage=[])
    assert blocking_recall([ana, bo], [ok], truth) == 1.0
