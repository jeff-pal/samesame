"""Phase 0: a synthetic admissions office with perfect ground truth.

The university's CRM gives us the *registry*: one clean row per known person, with
the IDs each source system uses for them (the crosswalk). Later *batches* arrive from
other systems (old SIS, Common App, a test-score vendor, event forms). Each source
damages rows in its own way: typos, nicknames, family name first, romanization,
cut or re-hyphenated surnames, married names, changed emails and phones, program
abbreviations and legacy codes, missing or regenerated IDs. Contact fields are not a
free pass either: people move (new phone, ZIP and email at once), alums come back for
grad school (new level, program and term), the old SIS keeps a school email, and some
applicants type a parent's household email.

Because *we* caused the damage, we know the right answer for every row. Each
row's damage is recorded as tags, so the eval can tell you which kinds of damage
each matcher gets wrong.

Hard negatives are planted on purpose, because they are what cause false merges:
- twins: same last name, birth date, ZIP and phone (sometimes one shared email); different first names
- namesakes: same full name, different birth date and ZIP
- parent/child: an alum parent in the registry; the child applies with the same name
- bait: a new applicant who shares a registry person's name
- id_collision: an old-SIS row whose ID equals a *different* person's CRM ID
- ghost_ring (batch 5): 12 new "applicants" sharing one phone, ZIP and email pattern

Everything is driven by random.Random(seed): the same seed gives the same files.
"""

from __future__ import annotations

import json
import random
import string
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from .models import Record, Truth
from .normalize import clean, email_local

# --- vocabularies --------------------------------------------------------------------------
# Name pools only shape realistic name damage (who might write the family name first).
# They are never stored on a Record.

NAME_POOLS: dict[str, tuple[list[str], list[str]]] = {
    "general": (
        ["Matthew", "Michael", "William", "Elizabeth", "Katherine", "Alexander", "Benjamin",
         "Christopher", "Daniel", "Jonathan", "Joseph", "Nicholas", "Robert", "Samuel", "Thomas",
         "Anthony", "Andrew", "James", "Jennifer", "Jessica", "Margaret", "Rebecca", "Victoria",
         "Isabella", "Sophia", "Olivia", "Emily", "Abigail", "Madison", "Natalie", "Zoë", "Chloé",
         "Aaliyah", "Jayden", "Liam", "Noah", "Ethan", "Caleb", "Aiden", "Hannah", "Leah", "Stephen",
         "Imani", "Malik", "Jasmine", "DeShawn"],
        ["Smith", "Johnson", "Williams", "Brown", "Jones", "Miller", "Davis", "Wilson", "Anderson",
         "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Thompson", "White", "Harris", "Clark",
         "Lewis", "Robinson", "Walker", "Young", "Allen", "Meyer", "Reid", "Schmidt", "O'Brien",
         "Kowalski", "Okafor", "Haddad", "Washington", "Smith-Richards", "Taylor-Brooks",
         "Okafor-Grant", "Johnson-Lee"],
    ),
    "spanish": (
        ["José", "María", "Andrés", "Sofía", "Lucía", "Joaquín", "Mateo", "Valentina", "Alejandro",
         "Camila", "Diego", "Gabriela"],
        ["Garcia", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Peña", "Muñoz",
         "Ibáñez", "García López", "Pérez Soto", "Hernández Ruiz", "Ramírez Castillo",
         "Martínez-Vega"],
    ),
    "east_asian": (
        ["Wei", "Jing", "Min", "Hao", "Mei", "Jun", "Xin", "Yuki", "Hiroshi", "Ji-woo", "Seo-yeon",
         "Lan"],
        ["Zhang", "Chang", "Hsu", "Xu", "Lee", "Li", "Wang", "Huang", "Wong", "Chen", "Liu", "Kim",
         "Park", "Tanaka", "Nguyen", "Tran"],
    ),
    "south_asian": (
        ["Priya", "Arjun", "Rohan", "Ananya", "Aditya", "Kavya", "Vikram", "Neha", "Sanjay", "Divya"],
        ["Patel", "Shah", "Gupta", "Reddy", "Iyer", "Singh", "Krishnan", "Rao"],
    ),
}
POOL_WEIGHTS = {"general": 0.50, "spanish": 0.20, "east_asian": 0.18, "south_asian": 0.12}

# Nicknames a person (or an LLM) knows, but string similarity does not: Bob/Robert scores low.
NICKNAMES = {
    "Matthew": ["Matt"], "Michael": ["Mike"], "William": ["Will", "Bill"],
    "Elizabeth": ["Liz", "Beth"], "Katherine": ["Kate", "Katie"], "Alexander": ["Alex"],
    "Benjamin": ["Ben"], "Christopher": ["Chris"], "Daniel": ["Dan", "Danny"],
    "Jonathan": ["Jon"], "Joseph": ["Joe"], "Nicholas": ["Nick"], "Robert": ["Bob", "Rob"],
    "Samuel": ["Sam"], "Thomas": ["Tom"], "Anthony": ["Tony"], "Andrew": ["Drew", "Andy"],
    "James": ["Jim", "Jamie"], "Jennifer": ["Jen"], "Jessica": ["Jess"],
    "Margaret": ["Maggie", "Peggy"], "Rebecca": ["Becky"], "Victoria": ["Tori"],
    "Isabella": ["Bella"], "Abigail": ["Abby"], "Madison": ["Maddie"], "Natalie": ["Nat"],
    "Stephen": ["Steve"], "Alejandro": ["Alex"], "Gabriela": ["Gabi"], "José": ["Pepe"],
    "Aditya": ["Adi"], "Vikram": ["Vik"],
}

# Spellings that sound alike.
PHONETIC = {
    "Matthew": ["Mathew", "Matheu"], "Michael": ["Micheal", "Mikael"],
    "Katherine": ["Catherine", "Kathryn"], "Jonathan": ["Johnathan", "Jonathon"],
    "Aiden": ["Aidan", "Ayden"], "Jayden": ["Jaden", "Jaiden"], "Caleb": ["Kaleb"],
    "Sophia": ["Sofia"], "Isabella": ["Isabela"], "Hannah": ["Hanna"], "Leah": ["Lea"],
    "Stephen": ["Steven"], "Zoë": ["Zoey"], "Rebecca": ["Rebekah"], "Emily": ["Emilee"],
    "Priya": ["Preeya"], "Imani": ["Imanee"],
    "Smith": ["Smyth"], "Johnson": ["Jonson"], "Thompson": ["Thomson"], "Meyer": ["Meier"],
    "Reid": ["Reed"], "Schmidt": ["Schmitt"], "Nguyen": ["Nguyenn"], "Clark": ["Clarke"],
    "Allen": ["Allan"], "Reddy": ["Reddi"], "Gupta": ["Guptha"],
}

# One family name, two romanizations (Wade-Giles vs pinyin, Cantonese vs Mandarin).
ROMANIZATION = {
    "Hsu": ["Xu"], "Xu": ["Hsu"], "Lee": ["Li"], "Li": ["Lee"],
    "Chang": ["Zhang"], "Zhang": ["Chang"], "Wong": ["Huang"], "Huang": ["Wong"],
}

ACCENTS = str.maketrans("áéíóúñüëÁÉÍÓÚÑÜË", "aeiounueAEIOUNUE")

# Fictional phone numbers only: the 555-0100..555-0199 block.
AREA_CODES = ["212", "213", "215", "202", "206", "214", "303", "305", "312", "313", "404", "415",
              "469", "503", "512", "602", "617", "619", "646", "702", "713", "718", "720", "773",
              "786", "804", "808", "818", "832", "857", "858", "917", "919", "929", "971", "978"]
# Only used once the 36 codes above run out (about 1,200 people): small datasets stay byte-identical.
EXTRA_AREA_CODES = ["201", "203", "205", "207", "208", "210", "216", "217", "224", "225", "228", "231",
                    "234", "239", "240", "248", "251", "252", "253", "254", "256", "260", "262", "267",
                    "269", "270", "276", "281", "301", "302", "304", "307", "308", "309", "310", "314",
                    "315", "316", "317", "318", "319", "320", "321", "323", "325", "330", "331", "334",
                    "336", "337", "339", "347", "351", "352", "360", "361", "385", "386", "401", "402",
                    "405", "406", "407", "408", "409", "410", "412", "413", "414", "417", "419", "423",
                    "424", "425", "430", "432", "434", "435", "440", "443", "458", "463", "475", "478",
                    "479", "480", "484", "501", "502", "504", "505", "507", "508", "509", "510", "513"]
PHONE_TRIES = 2000   # random draws per area-code pool before widening it (or giving up)
# Example domains only (RFC 2606): no real providers.
PERSONAL_DOMAINS = ["mail.example.com", "inbox.example.com", "post.example.org", "home.example.net"]
SCHOOL_DOMAINS = ["alumni.example.edu", "student.example.edu"]
OLD_SCHOOL_DOMAINS = ["alumni.example.edu", "highschool.example.org"]
HOUSEHOLD_DOMAINS = ["home.example.net", "family.example.com"]
TERMS = [f"Fall {y}" for y in range(2020, 2027)]
CURRENT_YEAR = 2026                 # batches arrive for the Fall 2026 cycle
ALUM_YEARS = (4, 8)                 # an alum's undergraduate entry term is this many years back


@dataclass(frozen=True)
class Program:
    name: str                       # canonical, as the CRM stores it
    code: str                       # legacy SIS code, e.g. GR-MBA-FT
    level: str                      # undergraduate | graduate
    variants: tuple[str, ...]       # abbreviations real people type


PROGRAMS: list[Program] = [
    Program("MBA (Full-Time)", "GR-MBA-FT", "graduate",
            ("MBA FT", "MBA Full Time", "MBA (FT)", "Master of Business Administration - Full Time")),
    Program("MBA (Part-Time)", "GR-MBA-PT", "graduate",
            ("MBA PT", "MBA Part Time", "Master of Business Administration - Part Time")),
    Program("MS Finance", "GR-FIN-MS", "graduate", ("MS Fin", "M.S. Finance", "Master of Science in Finance")),
    Program("MS Data Science", "GR-DS-MS", "graduate",
            ("MS DS", "MS Data Sci", "Master of Science in Data Science")),
    Program("MS Computer Science", "GR-CS-MS", "graduate", ("MS CS", "MS Comp Sci", "M.S. Computer Science")),
    Program("MS Mechanical Engineering", "GR-ME-MS", "graduate",
            ("MS Mech Eng", "MS Mech Engr", "Master of Science in Mechanical Engineering")),
    Program("Master of Public Policy", "GR-PP-FT", "graduate", ("MPP", "M.P.P.")),
    Program("BS Computer Science", "UG-CS-BS", "undergraduate",
            ("BS CS", "B.S. Comp Sci", "Bachelor of Science in Computer Science")),
    Program("BA Economics", "UG-ECON-BA", "undergraduate",
            ("BA Econ", "B.A. Economics", "Bachelor of Arts in Economics")),
    Program("BS Biology", "UG-BIO-BS", "undergraduate", ("BS Bio", "B.S. Biology", "Bachelor of Science in Biology")),
    Program("BA English", "UG-ENG-BA", "undergraduate", ("BA Eng", "B.A. English", "Bachelor of Arts in English")),
    Program("BS Mechanical Engineering", "UG-ME-BS", "undergraduate",
            ("BS Mech Eng", "BS Mech Engr", "Bachelor of Science in Mechanical Engineering")),
    Program("BA Psychology", "UG-PSY-BA", "undergraduate",
            ("BA Psych", "BA Psy", "Bachelor of Arts in Psychology")),
    Program("BS Data Science", "UG-DS-BS", "undergraduate", ("BS DS", "BS Data Sci")),
    Program("BS Finance", "UG-FIN-BS", "undergraduate", ("BS Fin", "Bachelor of Science in Finance")),
]
PROGRAMS_BY_LEVEL = {lvl: [p for p in PROGRAMS if p.level == lvl] for lvl in ("undergraduate", "graduate")}

# Systems that have their own IDs in the registry crosswalk, with coverage rates.
CROSSWALK_COVERAGE = {"common_app": 0.55, "test_scores": 0.50, "legacy_sis": 0.60}
BATCH_SOURCES: dict[int, str] = {2: "legacy_sis", 3: "common_app", 4: "test_scores", 5: "events"}

PERSON_TAGS = {"twin", "namesake", "parent_child", "bait", "new_applicant", "ghost_ring"}
ALL_TAGS = PERSON_TAGS | {
    "id_missing", "id_changed", "id_collision", "nickname", "phonetic_first", "typo_first",
    "phonetic_last", "typo_last", "compound_cut", "accents_dropped", "names_swapped",
    "family_name_first", "romanization", "hyphen_changed", "last_name_changed", "dob_missing",
    "dob_day_month_swapped", "email_changed", "email_missing", "phone_missing", "phone_changed",
    "program_abbrev", "program_code", "program_switched", "reapplicant",
    "moved", "level_changed", "email_old", "email_shared",
}


@dataclass
class Person:
    person_id: str
    first_name: str
    last_name: str
    birth_date: date
    email: str
    phone: str
    postal_code: str
    level: str
    entry_term: str
    program: Program
    pool: str
    known_ids: dict[str, str] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)   # twin, namesake, parent_child
    shared_email: bool = False                      # uses one household email with a twin


# --- damage --------------------------------------------------------------------------------

def _typo(rng: random.Random, word: str) -> str:
    if len(word) < 4:
        return word
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(["drop", "swap", "replace", "double"])
    if op == "drop":
        return word[:i] + word[i + 1:]
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "double":
        return word[:i] + word[i] + word[i:]
    return word[:i] + rng.choice(string.ascii_lowercase) + word[i + 1:]


def _hyphen_variant(rng: random.Random, last: str) -> str:
    """Smith-Richards -> Smith Richards | Smith | SmithRichards."""
    a, b = last.split("-", 1)
    return rng.choice([f"{a} {b}", a, f"{a}{b}"])


@dataclass
class DamageProfile:
    """Probabilities of each kind of damage for one source system."""

    id_missing: float
    id_changed: float
    nickname: float = 0.10
    phonetic: float = 0.08
    first_typo: float = 0.06
    last_typo: float = 0.05
    last_phonetic: float = 0.05
    swap_names: float = 0.03
    family_first: float = 0.15      # only for names where the family name usually comes first
    romanization: float = 0.30      # only for surnames with two romanizations
    drop_accents: float = 0.6
    compound_cut: float = 0.5
    hyphen_changed: float = 0.4
    last_name_changed: float = 0.03  # graduate applicants only (marriage)
    dob_missing: float = 0.05
    dob_swap: float = 0.03
    email_changed: float = 0.25
    email_missing: float = 0.05
    email_old: float = 0.0          # an old school address (old systems only)
    email_shared: float = 0.04      # a parent's household email
    phone_missing: float = 0.08
    phone_changed: float = 0.12
    moved: float = 0.06             # new phone, ZIP and email at once
    level_changed: float = 0.25     # alums only: back for grad school
    program_abbrev: float = 0.25
    program_code: float = 0.0
    program_switched: float = 0.04
    reapplicant: float = 0.06


PROFILES: dict[str, DamageProfile] = {
    # The pre-migration SIS: IDs regenerated or lost, legacy codes, old school emails, DOB swaps,
    # people who moved since the last record.
    "legacy_sis": DamageProfile(id_missing=0.45, id_changed=0.30, program_code=0.45, program_abbrev=0.20,
                                dob_swap=0.10, dob_missing=0.18, email_changed=0.30, email_old=0.20,
                                phone_changed=0.20, moved=0.20, level_changed=0.0, reapplicant=0.04),
    # Clean-ish; applicants type their own names (some nicknames); reapplicants show up here.
    "common_app": DamageProfile(id_missing=0.05, id_changed=0.05, nickname=0.12, dob_missing=0.10,
                                dob_swap=0.02, email_changed=0.25, email_shared=0.06, phone_changed=0.12,
                                moved=0.14, level_changed=0.30, reapplicant=0.12),
    # Test-score vendor: names typed by the student, DOB always present, phone often absent.
    "test_scores": DamageProfile(id_missing=0.10, id_changed=0.05, first_typo=0.10, last_typo=0.08,
                                 dob_missing=0.0, dob_swap=0.04, email_changed=0.30, phone_missing=0.30,
                                 phone_changed=0.10, moved=0.18, level_changed=0.25, program_abbrev=0.30,
                                 reapplicant=0.05),
    # Fairs, info sessions, inquiry forms: no DOB, nicknames, personal or household email.
    "events": DamageProfile(id_missing=0.50, id_changed=0.0, nickname=0.20, dob_missing=0.60,
                            email_changed=0.40, email_missing=0.03, email_shared=0.08, phone_missing=0.10,
                            phone_changed=0.15, moved=0.06, level_changed=0.08, program_abbrev=0.35,
                            reapplicant=0.10),
}


# --- generator -----------------------------------------------------------------------------

class AdmissionsGenerator:
    def __init__(self, seed: int = 42, n_people: int = 600) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.n_people = n_people
        self.people: list[Person] = []
        self.parents: list[Person] = []
        self._next_person = 0
        self._used_ids: set[str] = set()      # across all systems: collisions only when planted
        self._used_emails: set[str] = set()
        self._used_phones: set[str] = set()
        self._build_people()
        self._registry_names = {(p.first_name, p.last_name) for p in self.people}

    # ids and contact details
    def _person_id(self) -> str:
        self._next_person += 1
        return f"P{self._next_person:05d}"

    def _system_id(self, rng: random.Random) -> str:
        """A fresh 7-digit id, never used by any system."""
        while True:
            sid = str(rng.randint(1_000_000, 9_999_999))
            if sid not in self._used_ids:
                self._used_ids.add(sid)
                return sid

    @staticmethod
    def area_codes() -> list[str]:
        return AREA_CODES + EXTRA_AREA_CODES

    def _phone(self, rng: random.Random) -> str:
        """A free fictional number: an area code and 555-0100..0199 (100 numbers per area code).

        Draws from the 36 common codes first; once they are nearly full, from all of them.
        """
        for codes in (AREA_CODES, self.area_codes()):
            for _ in range(PHONE_TRIES):
                p = f"({rng.choice(codes)}) 555-01{rng.randint(0, 99):02d}"
                if p not in self._used_phones:
                    self._used_phones.add(p)
                    return p
        raise ValueError(f"no free phone number after {2 * PHONE_TRIES} tries: "
                         f"{len(self._used_phones)} used of {100 * len(self.area_codes())}; add area codes")

    @staticmethod
    def _zip(rng: random.Random) -> str:
        return f"{rng.randint(1001, 99950):05d}"

    def _email(self, rng: random.Random, first: str, last: str, domain: str | None = None,
               avoid: str | None = None) -> str:
        f, l = clean(first).replace(" ", ""), clean(last).replace(" ", "")
        for _ in range(50):
            dom = domain or rng.choice(PERSONAL_DOMAINS + SCHOOL_DOMAINS)
            local = rng.choice([
                f"{f}.{l}", f"{f}{l}{rng.randint(0, 99):02d}", f"{f[0]}{l}", f"{f}_{l}{rng.randint(0, 99):02d}",
                f"{l}.{f}", f"{f}{l[0]}{rng.randint(0, 99):02d}",
            ])
            e = f"{local}@{dom}"
            if e not in self._used_emails and e != avoid:
                self._used_emails.add(e)
                return e
        raise RuntimeError("could not find a free email")

    def _take_email(self, rng: random.Random, options) -> str:
        """The first free address from a generator of candidates (it must not run dry)."""
        for _ in range(50):
            e = next(options)
            if e not in self._used_emails:
                self._used_emails.add(e)
                return e
        raise RuntimeError("could not find a free email")

    def _email_unlike(self, rng: random.Random, first: str, last: str, old: str) -> str:
        """A new personal address with another handle: shares no local part with `old`."""
        f, l = clean(first).replace(" ", ""), clean(last).replace(" ", "")

        def options():
            while True:
                nn = f"{rng.randint(0, 99):02d}"
                local = rng.choice([f"{l}.{f}{nn}", f"{f[0]}{l}{nn}", f"{f}{l[0]}{nn}", f"{f[:3]}{l[:3]}{nn}"])
                e = f"{local}@{rng.choice(PERSONAL_DOMAINS)}"
                if email_local(e) != email_local(old):
                    yield e
        return self._take_email(rng, options())

    def _old_school_email(self, rng: random.Random, p: Person) -> str:
        """The address an old system kept: an alumni mailbox or a high-school account."""
        f, l = clean(p.first_name).replace(" ", ""), clean(p.last_name).replace(" ", "")
        grad = f"{(p.birth_date.year + 18) % 100:02d}"

        def options():
            yield f"{f}.{l}@{OLD_SCHOOL_DOMAINS[0]}"
            while True:
                local = rng.choice([f"{f[0]}{l}{grad}", f"{l}{f[0]}{grad}", f"{f}.{l}{grad}"])
                yield f"{local}@{rng.choice(OLD_SCHOOL_DOMAINS)}"
        return self._take_email(rng, (e for e in options() if e != p.email))

    def _household_email(self, rng: random.Random, first: str, last: str) -> str:
        """A parent's or the family's address: the applicant's own first name is not in it."""
        own, l = clean(first).replace(" ", ""), clean(last).replace(" ", "")

        def options():
            while True:
                parent = clean(rng.choice(NAME_POOLS["general"][0]))
                if own in parent or parent in own:
                    continue
                local = rng.choice([f"{parent}.{l}", f"the{l}family", f"{l}family{rng.randint(1, 99)}",
                                    f"{parent[0]}{l}{rng.randint(60, 89)}"])
                yield f"{local}@{rng.choice(HOUSEHOLD_DOMAINS)}"
        return self._take_email(rng, options())

    # people
    def _name(self, rng: random.Random) -> tuple[str, str, str]:
        pool = rng.choices(list(POOL_WEIGHTS), weights=list(POOL_WEIGHTS.values()))[0]
        firsts, lasts = NAME_POOLS[pool]
        first = rng.choice(firsts)
        if rng.random() < 0.15:   # US-diverse: mixed-heritage names
            lasts = NAME_POOLS[rng.choice(list(NAME_POOLS))][1]
        return first, rng.choice(lasts), pool

    @staticmethod
    def _birth_date(rng: random.Random, level: str, term: str) -> date:
        year = int(term.split()[1])
        age = 18 if level == "undergraduate" else rng.randint(22, 34)
        return date(year - age, 9, 1) - timedelta(days=rng.randint(0, 364))

    def _new_person(self, rng: random.Random, first: str | None = None, last: str | None = None,
                    level: str | None = None, term: str | None = None, tags=None,
                    avoid_registry_names: bool = False) -> Person:
        gen_first, gen_last, pool = self._name(rng)
        while avoid_registry_names and first is None and (gen_first, gen_last) in self._registry_names:
            gen_first, gen_last, pool = self._name(rng)
        if first is not None:   # a given name (twin, bait, namesake): use the pool it comes from
            pool = next((k for k, (firsts, _) in NAME_POOLS.items() if first in firsts), pool)
        first, last = first or gen_first, last or gen_last
        level = level or ("undergraduate" if rng.random() < 0.65 else "graduate")
        term = term or rng.choices(TERMS, weights=[1, 1, 2, 2, 3, 4, 5])[0]
        p = Person(
            person_id=self._person_id(), first_name=first, last_name=last,
            birth_date=self._birth_date(rng, level, term), email="", phone=self._phone(rng),
            postal_code=self._zip(rng), level=level, entry_term=term,
            program=rng.choice(PROGRAMS_BY_LEVEL[level]), pool=pool, tags=list(tags or []),
        )
        p.email = self._email(rng, first, last)
        return p

    def _give_ids(self, p: Person) -> None:
        p.known_ids["crm"] = self._system_id(self.rng)
        for system, rate in CROSSWALK_COVERAGE.items():
            if self.rng.random() < rate:
                p.known_ids[system] = self._system_id(self.rng)

    def _alum_parent(self) -> Person:
        rng = self.rng
        dob = date(rng.randint(1960, 1980), rng.randint(1, 12), rng.randint(1, 28))
        term = f"Fall {min(2005, max(1990, dob.year + rng.randint(23, 30)))}"
        p = self._new_person(rng, level="graduate", term=term, tags=["parent_child"])
        p.birth_date = dob
        p.email = self._email(rng, p.first_name, p.last_name, domain="alumni.example.edu")
        return p

    def _build_people(self) -> None:
        rng = self.rng
        n_parents = max(6, self.n_people // 40)
        for _ in range(n_parents):
            p = self._alum_parent()
            self.parents.append(p)
            self.people.append(p)
        while len(self.people) < self.n_people:
            p = self._new_person(rng)
            if p.level == "undergraduate" and rng.random() < 0.25:
                # an alum: entered years ago, so a later batch may bring them back for grad school
                p.entry_term = f"Fall {CURRENT_YEAR - rng.randint(*ALUM_YEARS)}"
                p.birth_date = self._birth_date(rng, p.level, p.entry_term)
            self.people.append(p)
            roll = rng.random()
            if roll < 0.05:  # twin: same last name, DOB, ZIP, phone; usually same level and term
                firsts = [f for f in NAME_POOLS[p.pool][0] if f != p.first_name
                          and f not in NICKNAMES.get(p.first_name, [])]
                t = self._new_person(rng, first=rng.choice(firsts), last=p.last_name,
                                     level=p.level, term=p.entry_term, tags=["twin"])
                t.birth_date, t.postal_code, t.phone = p.birth_date, p.postal_code, p.phone
                if rng.random() < 0.5:
                    t.program = p.program
                if rng.random() < 0.3:   # one household email for both
                    t.email, t.shared_email, p.shared_email = p.email, True, True
                p.tags.append("twin")
                self.people.append(t)
            elif roll < 0.10:  # namesake: same full name, different DOB, ZIP, phone
                n = self._new_person(rng, first=p.first_name, last=p.last_name, tags=["namesake"])
                while n.birth_date == p.birth_date or n.postal_code == p.postal_code:
                    n.birth_date += timedelta(days=rng.randint(30, 900))
                    n.postal_code = self._zip(rng)
                p.tags.append("namesake")
                self.people.append(n)
        for p in self.people:
            self._give_ids(p)

    # rows
    @staticmethod
    def _clean_row(p: Person, record_id: str, system: str, source_id: str | None) -> Record:
        return Record(
            record_id=record_id, source_system=system, source_id=source_id,
            known_ids=dict(p.known_ids) if system == "crm" else {},
            first_name=p.first_name, last_name=p.last_name, birth_date=p.birth_date,
            email=p.email, phone=p.phone, postal_code=p.postal_code, level=p.level,
            entry_term=p.entry_term, program=p.program.name,
        )

    def registry(self) -> tuple[list[Record], dict[str, Truth]]:
        rows, truth = [], {}
        for i, p in enumerate(self.people, 1):
            rid = f"r-{i:04d}"
            rows.append(self._clean_row(p, rid, "crm", p.known_ids["crm"]))
            truth[rid] = Truth(person_id=p.person_id, damage=list(p.tags) + ["email_shared"] * p.shared_email)
        return rows, truth

    def _damage(self, rng: random.Random, p: Person, row: Record, prof: DamageProfile,
                system: str, known: bool = True) -> tuple[Record, list[str]]:
        """`known`: the person is in the registry. Only they can move or come back as an alum."""
        tags: list[str] = []
        r = row.model_copy()

        # IDs: the crosswalk id for this system if the person has one, else a fresh one.
        roll = rng.random()
        if roll < prof.id_missing:
            r.source_id, _ = None, tags.append("id_missing")
        elif roll < prof.id_missing + prof.id_changed:
            r.source_id, _ = self._system_id(rng), tags.append("id_changed")
        else:
            r.source_id = p.known_ids.get(system) or self._system_id(rng)

        # an alum back for grad school: new level, term and (below) a graduate program
        alum_years = CURRENT_YEAR - int(p.entry_term.split()[1])
        level_changed = (known and p.level == "undergraduate" and ALUM_YEARS[0] <= alum_years <= ALUM_YEARS[1]
                         and rng.random() < prof.level_changed)
        if level_changed:
            r.level, r.entry_term = "graduate", rng.choice(["Fall 2025", "Fall 2026"])
            tags.append("level_changed")

        # first name
        first = r.first_name
        roll = rng.random()
        if roll < prof.nickname:
            if first in NICKNAMES:
                first, _ = rng.choice(NICKNAMES[first]), tags.append("nickname")
        elif roll < prof.nickname + prof.phonetic:
            if first in PHONETIC:
                first, _ = rng.choice(PHONETIC[first]), tags.append("phonetic_first")
        elif roll < prof.nickname + prof.phonetic + prof.first_typo:
            first, _ = _typo(rng, first), tags.append("typo_first")

        # last name
        last = r.last_name
        if r.level == "graduate" and rng.random() < prof.last_name_changed:
            pool_lasts = NAME_POOLS["general"][1]
            last, _ = rng.choice([n for n in pool_lasts if n != last and "-" not in n]), tags.append("last_name_changed")
        elif " " in last and rng.random() < prof.compound_cut:
            last, _ = last.split(" ")[0], tags.append("compound_cut")
        elif "-" in last and rng.random() < prof.hyphen_changed:
            last, _ = _hyphen_variant(rng, last), tags.append("hyphen_changed")
        elif last in ROMANIZATION and rng.random() < prof.romanization:
            last, _ = rng.choice(ROMANIZATION[last]), tags.append("romanization")
        else:
            roll = rng.random()
            if roll < prof.last_phonetic:
                if last in PHONETIC:
                    last, _ = rng.choice(PHONETIC[last]), tags.append("phonetic_last")
            elif roll < prof.last_phonetic + prof.last_typo:
                last, _ = _typo(rng, last), tags.append("typo_last")

        if (first + last).translate(ACCENTS) != first + last and rng.random() < prof.drop_accents:
            first, last = first.translate(ACCENTS), last.translate(ACCENTS)
            tags.append("accents_dropped")
        if p.pool == "east_asian" and rng.random() < prof.family_first:
            first, last = last, first
            tags.append("family_name_first")
        elif rng.random() < prof.swap_names:
            first, last = last, first
            tags.append("names_swapped")
        r.first_name, r.last_name = first, last

        # birth date
        roll = rng.random()
        if roll < prof.dob_missing:
            r.birth_date, _ = None, tags.append("dob_missing")
        elif roll < prof.dob_missing + prof.dob_swap and p.birth_date.day <= 12 \
                and p.birth_date.day != p.birth_date.month:
            d = p.birth_date
            r.birth_date, _ = date(d.year, d.day, d.month), tags.append("dob_day_month_swapped")

        # reapplied for another cycle (an alum back for grad school already has a new term)
        reapplicant = not level_changed and rng.random() < prof.reapplicant
        if reapplicant:
            r.entry_term = rng.choice([t for t in TERMS if t != p.entry_term])
            tags.append("reapplicant")

        # contact details. Moved: new phone, ZIP and email at once (common for reapplicants, and
        # for alums: years after graduation, most live somewhere else).
        if known and rng.random() < prof.moved + (0.25 if reapplicant else 0.6 if level_changed else 0.0):
            r.phone, r.email = self._phone(rng), self._email_unlike(rng, p.first_name, p.last_name, p.email)
            while r.postal_code == p.postal_code:
                r.postal_code = self._zip(rng)
            tags.append("moved")
        else:
            roll = rng.random()
            cut = [prof.email_missing, prof.email_changed, prof.email_old, prof.email_shared]
            if roll < cut[0]:
                r.email, _ = None, tags.append("email_missing")
            elif roll < sum(cut[:2]):
                r.email, _ = self._email(rng, p.first_name, p.last_name, avoid=p.email), tags.append("email_changed")
            elif roll < sum(cut[:3]):
                r.email, _ = self._old_school_email(rng, p), tags.append("email_old")
            elif roll < sum(cut):
                r.email, _ = self._household_email(rng, p.first_name, p.last_name), tags.append("email_shared")
            elif (reapplicant or level_changed) and rng.random() < 0.6:   # a new cycle, a new address
                r.email, _ = self._email(rng, p.first_name, p.last_name, avoid=p.email), tags.append("email_changed")
            roll = rng.random()
            if roll < prof.phone_missing:
                r.phone, _ = None, tags.append("phone_missing")
            elif roll < prof.phone_missing + prof.phone_changed:
                r.phone, _ = self._phone(rng), tags.append("phone_changed")
        if p.shared_email and r.email == p.email:
            tags.append("email_shared")      # a twin's row still carries the household email

        # program
        program = p.program
        if level_changed:
            program = rng.choice(PROGRAMS_BY_LEVEL["graduate"])
        elif rng.random() < prof.program_switched:
            program = rng.choice([q for q in PROGRAMS_BY_LEVEL[p.level] if q != program])
            tags.append("program_switched")
        roll = rng.random()
        if roll < prof.program_code:
            r.program, _ = program.code, tags.append("program_code")
        elif roll < prof.program_code + prof.program_abbrev:
            r.program, _ = rng.choice(program.variants), tags.append("program_abbrev")
        else:
            r.program = program.name
        return r, tags

    def _child_of(self, rng: random.Random, parent: Person, system: str) -> tuple[Person, Record]:
        """The child applies with the parent's first and last name, ZIP and often phone/home email."""
        lo, hi = parent.birth_date.year + 25, min(parent.birth_date.year + 35, 2008)
        dob = date(rng.randint(lo, hi), rng.randint(1, 12), rng.randint(1, 28))
        level = "undergraduate" if dob.year >= 2005 else "graduate"
        child = self._new_person(rng, first=parent.first_name, last=parent.last_name, level=level,
                                 term=rng.choice(["Fall 2025", "Fall 2026"]), tags=["new_applicant", "parent_child"])
        child.birth_date, child.postal_code = dob, parent.postal_code
        if rng.random() < 0.7:
            child.phone = parent.phone
        if rng.random() < 0.5:    # the family's email, often the parent's own
            child.email = parent.email
            child.tags.append("email_shared")
        row = self._clean_row(child, "", system, self._system_id(rng))
        if system == "events" and rng.random() < 0.5:
            row.birth_date = None
        return child, row

    def _ring(self, rng: random.Random, system: str, size: int = 12) -> list[tuple[Person, Record]]:
        """Ghost applicants: different names, one phone, one ZIP, one email domain, no DOB."""
        phone, zip_code = self._phone(rng), self._zip(rng)
        domain = rng.choice(PERSONAL_DOMAINS)
        out, names = [], set()
        while len(out) < size:
            p = self._new_person(rng, level="undergraduate", term="Fall 2026",
                                 tags=["new_applicant", "ghost_ring"], avoid_registry_names=True)
            if (p.first_name, p.last_name) in names:
                continue
            names.add((p.first_name, p.last_name))
            f, l = clean(p.first_name).replace(" ", ""), clean(p.last_name).replace(" ", "")
            p.phone, p.postal_code = phone, zip_code
            p.email = f"{f}.{l}{rng.randint(10, 99)}@{domain}"
            row = self._clean_row(p, "", system, self._system_id(rng))
            row.birth_date = None
            out.append((p, row))
        return out

    def _code_only_row(self, rng: random.Random, p: Person, record_id: str, system: str) -> tuple[Record, list[str]]:
        """An old-SIS row only the legacy program code can place (a person with a registry namesake).

        No ID, no birth date, a new phone and ZIP, and the old alumni mailbox with the same handle
        as the CRM email. Name and handle fit the person and their namesake alike (to a weighted
        score the handle is "just the name"); the program is a legacy code. Someone who can read
        UG-PSY-BA sees it is this person's program, not the namesake's. That still leaves only the
        name and a name-built handle (which namesakes share) as ties, so a careful judge sends the
        row to a person: decoding the code is useful evidence, not an anchor.
        """
        r = self._clean_row(p, record_id, system, None)
        local, _, domain = p.email.partition("@")
        mailbox = OLD_SCHOOL_DOMAINS[0] if domain != OLD_SCHOOL_DOMAINS[0] else SCHOOL_DOMAINS[1]
        r.email = self._take_email(rng, iter([f"{local}@{mailbox}"] + [f"{local}{k}@{mailbox}" for k in range(1, 60)]))
        r.birth_date, r.phone, r.program = None, self._phone(rng), p.program.code
        while r.postal_code == p.postal_code:
            r.postal_code = self._zip(rng)
        return r, ["id_missing", "dob_missing", "moved", "email_old", "program_code"]

    def batch(self, n: int, leave_rate: float = 0.03,
              new_rate: float = 0.06) -> tuple[list[Record], dict[str, Truth]]:
        """Batch `n` from one source system: continuing people (damaged), departures, new applicants."""
        rng = random.Random(self.seed * 1000 + n)
        system = BATCH_SOURCES.get(n, BATCH_SOURCES[2 + (n - 2) % 4])
        prof = PROFILES[system]
        parent_ids = {p.person_id for p in self.parents}

        # (person, base tags, prebuilt row or None)
        items: list[tuple[Person, list[str], Record | None]] = [
            (p, list(p.tags), None) for p in self.people
            if p.person_id not in parent_ids and rng.random() > leave_rate
        ]
        # New applicants. A third are bait: they share a name with someone in the registry.
        registry_pool = [p for p in self.people if p.person_id not in parent_ids]
        for _ in range(int(self.n_people * new_rate)):
            if rng.random() < 0.35:
                like = rng.choice(registry_pool)
                items.append((self._new_person(rng, like.first_name, like.last_name), ["new_applicant", "bait"], None))
            else:
                items.append((self._new_person(rng, avoid_registry_names=True), ["new_applicant"], None))
        # Children of alum parents: most come through event forms.
        for i, parent in enumerate(self.parents):
            home = 3 if i % 5 == 0 else 4 if i % 5 == 1 else 5
            if home == n:
                child, row = self._child_of(rng, parent, system)
                items.append((child, list(child.tags), row))
        if n == 5:
            for person, row in self._ring(rng, system):
                items.append((person, list(person.tags), row))
        rng.shuffle(items)

        # Cross-system ID reuse (batch 2): an old-SIS id equal to someone else's CRM id.
        collide: set[str] = set()
        if n == 2:
            eligible = [p for p, tags, row in items
                        if row is None and "new_applicant" not in tags and "legacy_sis" not in p.known_ids]
            collide = {p.person_id for p in rng.sample(eligible, min(len(eligible), max(3, self.n_people // 100)))}

        # Old-SIS rows that only a reader of legacy program codes can place: the person has a
        # registry namesake in a program of another field (see _code_only_row).
        code_only: set[str] = set()
        if system == "legacy_sis":
            def field(q: Person) -> str:
                return q.program.code.split("-")[1]
            by_name: dict[tuple[str, str], list[Person]] = {}
            for q in self.people:
                by_name.setdefault((q.first_name, q.last_name), []).append(q)
            eligible = [p for p, tags, row in items
                        if row is None and "namesake" in tags and p.person_id not in collide
                        and all(field(o) != field(p) for o in by_name[(p.first_name, p.last_name)] if o is not p)]
            code_only = {p.person_id for p in rng.sample(eligible, min(len(eligible), max(4, self.n_people // 100)))}

        rows, truth = [], {}
        for i, (p, base_tags, prebuilt) in enumerate(items, 1):
            rid = f"b{n}-{i:04d}"
            if prebuilt is not None:
                r, tags = prebuilt.model_copy(update={"record_id": rid}), []
            elif p.person_id in code_only:
                r, tags = self._code_only_row(rng, p, rid, system)
            else:
                clean_row = self._clean_row(p, rid, system, None)
                r, tags = self._damage(rng, p, clean_row, prof, system, known="new_applicant" not in base_tags)
                if p.person_id in collide:
                    tags = [t for t in tags if t not in ("id_missing", "id_changed")] + ["id_collision"]
                    other = rng.choice([q for q in self.people if q.person_id != p.person_id])
                    r.source_id = other.known_ids["crm"]
            rows.append(r)
            ring_id = "ring-1" if "ghost_ring" in base_tags else None
            truth[rid] = Truth(person_id=p.person_id, damage=base_tags + tags, ring_id=ring_id)
        return rows, truth


# --- files ---------------------------------------------------------------------------------

def write_jsonl(path: Path, rows: list[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(r.model_dump_json() + "\n")


def read_jsonl(path: Path) -> list[Record]:
    with path.open() as f:
        return [Record.model_validate_json(line) for line in f if line.strip()]


def generate(data_dir: Path, seed: int = 42, n_people: int = 600, batches: int = 5) -> dict:
    """Write registry.jsonl, batch_02.jsonl ... truth.json, admissions_rules.md and summary.json."""
    gen = AdmissionsGenerator(seed=seed, n_people=n_people)
    truth: dict[str, Truth] = {}
    registry, t = gen.registry()
    write_jsonl(data_dir / "registry.jsonl", registry)
    truth.update(t)
    summary: dict = {"seed": seed, "registry_rows": len(registry), "batches": {}}
    for n in range(2, batches + 1):
        rows, t = gen.batch(n)
        write_jsonl(data_dir / f"batch_{n:02d}.jsonl", rows)
        truth.update(t)
        summary["batches"][n] = {"rows": len(rows), "source_system": rows[0].source_system if rows else None}
    (data_dir / "truth.json").write_text(
        json.dumps({k: v.model_dump() for k, v in truth.items()}, indent=1)
    )
    (data_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    rules = data_dir / "admissions_rules.md"
    if not rules.exists():   # local knowledge for the RAG judge; edit it freely
        from .rag.precedents import DEFAULT_RULES
        rules.write_text("# Admissions rules (one per line). RAG puts these in the judge's prompt.\n"
                         + "".join(f"- {r}\n" for r in DEFAULT_RULES))
    return summary


def load_truth(data_dir: Path) -> dict[str, Truth]:
    raw = json.loads((data_dir / "truth.json").read_text())
    return {k: Truth.model_validate(v) for k, v in raw.items()}


def load_batch(data_dir: Path, n: int) -> tuple[list[Record], list[Record]]:
    """(registry, incoming) for one batch."""
    return read_jsonl(data_dir / "registry.jsonl"), read_jsonl(data_dir / f"batch_{n:02d}.jsonl")
