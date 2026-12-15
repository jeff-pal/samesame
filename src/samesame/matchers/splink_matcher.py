"""Baseline 4: Fellegi-Sunter with Splink on DuckDB.

Same model as fellegi_sunter.py, but done by the library a UK government team uses
in production: SQL generated for DuckDB, u from random sampling, m from EM over
several blocking rules, then predict(). Compare its parameters with our hand-written
model (`ss fs-params`) to see that they learn the same thing.

The comparisons mirror fs's levels, written as Splink comparison levels in SQL:
- first/last name: exact (or both parts crossed: family name first), Jaro-Winkler >= .92, >= .80
- birth date: exact, day and month swapped
- email: same address, same handle on another domain (unless the handle is built from the name)
- last 7 phone digits, ZIP, level, entry term: same or not
- program: same or not, and null when the levels differ (an alum back for grad school changes
  both; count it once, as fs does)
After EM, every m is floored at 1e-3 like fs: a level EM never saw among matches (a level
change in a batch with none) is unlikely, not impossible (-125 bits).
After predict(), the same decide-stage rules as fs: guard_generations (parent and child) and
guard_unanchored (no link on name, program and term alone).

One difference stays on purpose: Splink's prior is for two *random* records (about 1 in
600), fs's is for a *blocked* pair (about 1 in 35). Splink needs ~4 more bits to link.

Needs the optional extra:  pip install -e ".[splink]"
Works with Splink 4 and 5 (they register tables differently).
"""

from __future__ import annotations

import logging
from collections import defaultdict

from ..features import is_name_handle
from ..models import Candidate, Decision, Record
from ..normalize import clean, email_local, name_words, norm_email, norm_phone, parse_program, phonetic
from .base import FS_LOWER, FS_MARGIN_BITS, FS_UPPER, apply_guards, decide_with_thresholds, id_pass


M_FLOOR = 1e-3   # as in fs: no level is impossible among matches
U_UNSEEN = 1e-4  # a level random sampling never hit (a shared non-name email handle)


def _comparison(name: str, null_sql: str, levels: list[tuple[str, str]]) -> dict:
    """A Splink comparison as a dict: a null level, then (label, SQL) levels strongest first, then ELSE."""
    if " " not in null_sql:   # just a column name
        null_sql = f'"{null_sql}_l" IS NULL OR "{null_sql}_r" IS NULL'
    return {
        "output_column_name": name,
        "comparison_levels": [{"sql_condition": null_sql, "label_for_charts": "null", "is_null_level": True}]
        + [{"sql_condition": sql, "label_for_charts": label} for label, sql in levels]
        + [{"sql_condition": "ELSE", "label_for_charts": "different"}],
    }


def _name_comparison(col: str) -> dict:
    """Exact (straight, or both parts crossed as fs's `swapped`), then Jaro-Winkler >= .92 and >= .80."""
    crossed = '("first_name_l" = "last_name_r" AND "last_name_l" = "first_name_r")'
    return _comparison(col, col, [
        ("exact or family name first", f'"{col}_l" = "{col}_r" OR {crossed}'),
        ("very close (jw>=.92)", f'jaro_winkler_similarity("{col}_l", "{col}_r") >= 0.92'),
        ("close (jw>=.80)", f'jaro_winkler_similarity("{col}_l", "{col}_r") >= 0.80'),
    ])


def _row(r: Record) -> dict:
    p = parse_program(r.program)
    f, l = clean(r.first_name), clean(r.last_name)
    fw, lw = name_words(r.first_name), name_words(r.last_name)   # hyphen = space: "taylor brooks"
    tel = norm_phone(r.phone)
    local = email_local(r.email)
    if is_name_handle(local, r):   # built from the name (ethan.haddad44): namesakes write that too
        local = ""
    return {
        "unique_id": r.record_id,
        "first_name": f or None,
        "last_name": l or None,
        "first_ph": phonetic(fw[0]) if fw else None,
        "last_ph": phonetic(lw[0]) if lw else None,
        "first3": fw[0][:3] if fw and len(fw[0]) >= 3 else None,
        "last3": lw[0][:3] if lw and len(lw[0]) >= 3 else None,
        "dob_year": r.birth_date.year if r.birth_date else None,
        "dob": r.birth_date.isoformat() if r.birth_date else None,
        "email": norm_email(r.email) or None,
        "email_local": local or None,
        "phone7": tel[-7:] if len(tel) >= 7 else None,
        "postal_code": clean(r.postal_code) or None,
        "program_key": None if p.is_code else p.key(),
        "level": r.level,
        "entry_term": r.entry_term,
    }


class SplinkMatcher:
    name = "splink"

    def __init__(self, upper: float = FS_UPPER, lower: float = FS_LOWER, margin: float = FS_MARGIN_BITS,
                 seed: int = 1) -> None:
        self.upper, self.lower, self.margin, self.seed = upper, lower, margin, seed
        self.linker = None

    def _linker(self, master: list[Record], incoming: list[Record]):
        import pandas as pd
        import splink.comparison_library as cl
        from splink import Linker, SettingsCreator, block_on
        from splink.blocking_rule_library import CustomRule
        from splink.backends.duckdb import DuckDBAPI

        logging.getLogger("splink").setLevel(logging.ERROR)
        df_m = pd.DataFrame([_row(r) for r in master])
        df_i = pd.DataFrame([_row(r) for r in incoming])

        settings = SettingsCreator(
            link_type="link_only",
            comparisons=[
                _name_comparison("first_name"),
                _name_comparison("last_name"),
                _comparison("dob", "dob", [
                    ("exact", '"dob_l" = "dob_r"'),
                    ("day/month swapped", 'substr("dob_l", 1, 4) = substr("dob_r", 1, 4) AND '
                                          'substr("dob_l", 6, 2) = substr("dob_r", 9, 2) AND '
                                          'substr("dob_l", 9, 2) = substr("dob_r", 6, 2)')]),
                _comparison("email", '"email_l" IS NULL OR "email_r" IS NULL', [
                    ("same address", '"email_l" = "email_r"'),
                    ("same handle (not the name)", '"email_local_l" = "email_local_r"')]),
                cl.ExactMatch("phone7"),
                cl.ExactMatch("postal_code"),
                _comparison("program_key", '"program_key_l" IS NULL OR "program_key_r" IS NULL '
                                           'OR "level_l" <> "level_r"', [
                    ("same", '"program_key_l" = "program_key_r"')]),
                cl.ExactMatch("level"),
                cl.ExactMatch("entry_term"),
            ],
            # The same keys as blocking.BlockIndex (fs): phonetic name parts in either order,
            # name prefix + birth year, email handle, phone.
            blocking_rules_to_generate_predictions=[
                block_on("first_ph"),
                block_on("last_ph"),
                CustomRule("l.first_ph = r.last_ph"),      # family name first / swapped
                CustomRule("l.last_ph = r.first_ph"),
                block_on("first3", "dob_year"),
                block_on("last3", "dob_year"),
                CustomRule("l.first3 = r.last3 AND l.dob_year = r.dob_year"),
                CustomRule("l.last3 = r.first3 AND l.dob_year = r.dob_year"),
                block_on("email_local"),
                block_on("phone7"),
            ],
        )
        db_api = DuckDBAPI()
        tables = ([db_api.register(df_m, table_name="master"), db_api.register(df_i, table_name="incoming")]
                  if hasattr(db_api, "register") else None)   # Splink 5 registers tables once

        def make(settings):
            if tables is not None:
                return Linker(tables, settings, log_level=logging.ERROR)
            return Linker([df_m, df_i], settings, db_api, input_table_aliases=["master", "incoming"])  # Splink 4

        linker = make(settings)

        # Prior: count pairs that near-certain rules link, scaled up by their guessed recall.
        linker.training.estimate_probability_two_random_records_match(
            [block_on("first_name", "last_name", "dob"), block_on("last_name", "dob", "email_local")],
            recall=0.8)
        linker.training.estimate_u_using_random_sampling(max_pairs=5e5, seed=self.seed)
        # EM passes. Each learns the comparisons NOT in its blocking rule.
        # Pass 1, same birth date: learns names, email, phone, ZIP, program, level, term.
        # Pass 2, same first + last name: learns the birth date (and the other fields again;
        # Splink averages the two estimates). Block on the cleaned names,
        # not their phonetic codes: Splink only leaves out comparisons whose own columns
        # are in the rule, and with names still active EM lets an exact name outvote
        # everything and calls namesakes "matches" (birth date "different" then looks
        # almost harmless, about -1.5 bits instead of -3.7).
        # Don't train on "same phone" alone either: EM then learns that a match means
        # "same household" (twins, parent and child).
        linker.training.estimate_parameters_using_expectation_maximisation(block_on("dob"))
        linker.training.estimate_parameters_using_expectation_maximisation(block_on("first_name", "last_name"))
        # Floor m like fs does, then rebuild the linker from the trained model.
        model = linker.misc.save_model_to_json()
        for comp in model["comparisons"]:
            for lv in comp["comparison_levels"]:
                if not lv.get("is_null_level"):
                    lv["m_probability"] = max(lv.get("m_probability") or 0.0, M_FLOOR)
                    if lv.get("u_probability") is None:   # never seen among random pairs: rare
                        lv["u_probability"] = U_UNSEEN
        return make(model)

    def score_all(self, master: list[Record], rest: list[Record]) -> dict[str, list[Candidate]]:
        """Train, predict, and list each row's candidates by match weight. No guards yet."""
        self.linker = self._linker(master, rest)
        preds = self.linker.inference.predict(threshold_match_probability=0.01).as_pandas_dataframe()

        by_id = {m.record_id: m for m in master}
        incoming_ids = {r.record_id for r in rest}
        ranked: dict[str, list[Candidate]] = defaultdict(list)
        for row in preds.itertuples():
            a, b = row.unique_id_l, row.unique_id_r
            inc, mas = (a, b) if a in incoming_ids else (b, a)
            ranked[inc].append(Candidate(master=by_id[mas], score=round(float(row.match_probability), 5),
                                         features={"match_weight": round(float(row.match_weight), 2)}))
        return {r.record_id: sorted(ranked.get(r.record_id, []), key=lambda c: c.features["match_weight"],
                                    reverse=True) for r in rest}

    def match(self, master: list[Record], incoming: list[Record]) -> list[Decision]:
        decisions, rest = id_pass(master, incoming)
        if not rest:
            return decisions
        ranked = self.score_all(master, rest)
        for r in rest:
            cands = apply_guards(r, ranked[r.record_id], self.upper, self.lower)
            decisions.append(decide_with_thresholds(r, cands, self.upper, self.lower, self.margin,
                                                    stage="splink", gap_key="match_weight"))
        return decisions
