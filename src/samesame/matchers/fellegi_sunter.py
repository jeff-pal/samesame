"""Baseline 3: the Fellegi-Sunter model, written from scratch so you can read it.

Idea: each comparison (first name, last name, birth date, email, ...) lands in a
level, such as "exact", "close", "different". For each level we need two probabilities:

    m = P(level | the two records ARE the same person)
    u = P(level | the two records are NOT the same person)

The evidence a level gives is its match weight, log2(m / u):
- birth dates agree exactly: m ~ 0.9, u ~ 0.003  -> weight ~ +8 bits (strong evidence for)
- entry terms agree:         m ~ 0.6, u ~ 0.15   -> weight ~ +2 bits (weak evidence)
- birth dates differ:        m ~ 0.02, u ~ 0.99  -> weight ~ -5.6 bits (strong evidence against)

Add the prior and all weights, and you get the pair's total weight; turn it into a
probability with 2^w / (1 + 2^w). Then two thresholds decide link / review / new.

How we learn m and u without labels (this is what Splink does too):
- u from random pairs: almost every random pair is a non-match, so the level
  frequencies among random pairs estimate u.
- m with Expectation-Maximisation over blocked candidate pairs: guess m,
  compute each pair's match probability (E-step), re-estimate m as the
  probability-weighted level frequencies (M-step), repeat until stable.

Missing values (no birth date, no email, unreadable legacy program code) give a
null level: weight 0, neither for nor against.

Generation guard: FS treats household fields (name, phone, email, ZIP) as independent
evidence, so a parent and child who share a household get it double-counted; a decide-stage
rule (base.guard_generations) caps parent/child-like pairs. A second rule (base.guard_unanchored)
keeps a pair out of auto-link when only name, program and term agree (no birth date, email,
phone or ZIP in common).

A level change is counted once: when the levels differ, the program comparison is null
(an alum back for grad school always changes program too).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from ..blocking import BlockIndex
from ..features import compare
from ..normalize import clean, email_local, norm_phone
from ..models import Candidate, Decision, Record
from .base import FS_LOWER, FS_MARGIN_BITS, FS_UPPER, apply_guards, decide_with_thresholds, id_pass


def _name_level(f: dict, which: str) -> int:
    if f[f"{which}_exact"]:
        return 3
    if f[f"{which}_sim"] >= 0.92:
        return 2
    if f[f"{which}_sim"] >= 0.80 or f[f"{which}_phonetic"]:
        return 1
    return 0


@dataclass(frozen=True)
class Comparison:
    name: str
    labels: tuple[str, ...]          # level 0 .. n-1, weakest first

    def level(self, f: dict) -> int | None:
        match self.name:
            case "first_name":
                return _name_level(f, "first")
            case "last_name":
                return _name_level(f, "last")
            case "birth_date":
                return {"diff": 0, "day_month_swapped": 1, "exact": 2}.get(f["dob"])
            case "email":
                return {"diff": 0, "same_local": 1, "eq": 2}.get(f["email"])
            case "phone":
                return {"diff": 0, "eq": 1}.get(f["phone"])
            case "postal_code":
                return {"diff": 0, "eq": 1}.get(f["postal"])
            case "program":
                if not f["level_eq"]:   # an alum back for grad school: the level comparison counts it once
                    return None
                # "diff" (another degree family) is rare among random pairs, so its own m and u
                # were floor and smoothing noise (+2.5 bits for a different program). One bucket
                # for every other program keeps it what it is: evidence against.
                return {"diff": 0, "same_level": 0, "same_field": 1, "same": 2}.get(f["program"])
            case "level":
                return f["level_eq"]
            case "entry_term":
                return f["term_eq"]
        raise KeyError(self.name)


COMPARISONS = [
    Comparison("first_name", ("different", "close (jw>=.80 or phonetic)", "very close (jw>=.92)", "exact")),
    Comparison("last_name", ("different", "close (jw>=.80 or phonetic)", "very close (jw>=.92)", "exact")),
    Comparison("birth_date", ("different", "day/month swapped", "exact")),
    Comparison("email", ("different", "same local part", "exact")),
    Comparison("phone", ("different", "same")),
    Comparison("postal_code", ("different", "same")),
    Comparison("program", ("different program", "same field", "same program")),
    Comparison("level", ("different", "same")),
    Comparison("entry_term", ("different", "same")),
]


class FellegiSunterModel:
    def __init__(self, comparisons=COMPARISONS, max_iter: int = 30, seed: int = 0) -> None:
        self.comparisons = comparisons
        self.max_iter = max_iter
        self.seed = seed
        self.m: list[np.ndarray] = []
        self.u: list[np.ndarray] = []
        self.prior = 0.0          # P(match) for a blocked pair
        self.history: list[float] = []
        # What EM did, step by step (for the teaching app; scoring never reads these):
        # passes: one entry per EM pass; trace: one entry per iteration, iteration 0 = the start guess.
        self.passes: list[dict] = []
        self.trace: list[dict] = []

    def levels(self, f: dict) -> list[int]:
        return [(-1 if (lv := c.level(f)) is None else lv) for c in self.comparisons]

    def _matrix(self, feats: list[dict]) -> np.ndarray:
        return np.array([self.levels(f) for f in feats], dtype=int).reshape(-1, len(self.comparisons))

    # --- training ------------------------------------------------------------------------
    def estimate_u(self, master: list[Record], incoming: list[Record], n_pairs: int = 20_000) -> None:
        rng = random.Random(self.seed)
        feats = [compare(rng.choice(incoming), rng.choice(master)) for _ in range(n_pairs)]
        X = self._matrix(feats)
        self.u = []
        for j, c in enumerate(self.comparisons):
            col = X[:, j][X[:, j] >= 0]
            counts = np.bincount(col, minlength=len(c.labels)).astype(float) + 1.0  # +1 smoothing
            self.u.append(counts / counts.sum())

    def estimate_m(self, pass_feats: list[dict], learn: list[str], context: tuple[str, ...] = (),
                   max_iter: int | None = None, pass_name: str = "") -> float:
        """One EM pass, the way Splink trains.

        EM finds whatever splits the pairs into two groups best. If every pair shares a
        phone number, it may decide that "match" means "same household" and learn that
        a shared phone is the strongest evidence of the same person. The fix: train on a
        blocking rule and learn only the comparisons NOT used by that rule.

        pass B: pairs with the same birth date     -> learn email, phone, ZIP, program, level, entry term
        pass A: pairs sharing a phone or email key -> learn names + birth date
        pass B again, with the names as context    -> relearn email ... entry term (see train())

        `context`: comparisons already learned in an earlier pass. They vote in the E-step
        but are not re-estimated. Pass A needs them: a phone is shared by a whole family,
        and with names alone EM calls a brother or a parent "the same person", so it learns
        that a different birth date is only weak evidence (about -2 bits instead of -9).
        Returns the share of pairs EM thinks are matches (that pass's prior).
        """
        idx = [i for i, c in enumerate(self.comparisons) if c.name in learn]
        ctx = [i for i, c in enumerate(self.comparisons) if c.name in context]
        X_all = self._matrix(pass_feats)
        X = X_all[:, idx]
        # Context: comparisons learned in an earlier pass. They help the E-step tell
        # matches from look-alikes, but their m stays fixed in this pass.
        ctx_logit = np.zeros(len(X))
        for i in ctx:
            col = X_all[:, i]
            w = np.log2(self.m[i] / self.u[i])
            ctx_logit += np.where(col >= 0, w[np.clip(col, 0, None)], 0.0)
        prior = 0.1
        m = []
        for i in idx:  # start: higher levels more likely among matches
            w = np.array([(k + 1) ** 3 for k in range(len(self.comparisons[i].labels))], dtype=float)
            m.append(w / w.sum())
        u = [self.u[i] for i in idx]
        pass_name = pass_name or f"pass {len(self.passes) + 1}"
        self.passes.append({"name": pass_name, "learn": [self.comparisons[i].name for i in idx],
                            "context": [self.comparisons[i].name for i in ctx], "pairs": len(X)})

        def record(it: int, prior: float) -> None:
            self.trace.append({"pass": pass_name, "iter": it, "prior": float(prior),
                               "m": {self.comparisons[i].name: m[j].tolist() for j, i in enumerate(idx)}})

        record(0, prior)
        for it in range(1, (max_iter or self.max_iter) + 1):
            # E-step: P(match | levels) with the current m, the fixed u and this pass's prior
            logit = math.log2(prior / (1 - prior)) + ctx_logit
            for j in range(len(idx)):
                col = X[:, j]
                w = np.log2(m[j] / u[j])
                logit += np.where(col >= 0, w[np.clip(col, 0, None)], 0.0)
            p = 1.0 / (1.0 + np.power(2.0, -logit))
            # M-step: m = probability-weighted level frequencies
            for j, i in enumerate(idx):
                mask = X[:, j] >= 0
                counts = np.bincount(X[mask, j], weights=p[mask],
                                     minlength=len(self.comparisons[i].labels)) + 1e-3
                m[j] = np.maximum(counts / counts.sum(), 1e-3)   # floor: no level is impossible
                m[j] /= m[j].sum()
            new_prior = float(np.clip(p.mean(), 1e-4, 0.999))
            self.history.append(new_prior)
            record(it, new_prior)
            if abs(new_prior - prior) < 1e-7:
                break
            prior = new_prior
        for j, i in enumerate(idx):
            self.m[i] = m[j]
        return prior

    def train(self, master: list[Record], incoming: list[Record], blocked_pairs: int) -> None:
        self.passes, self.trace, self.history = [], [], []   # a second train() starts a fresh record
        self.estimate_u(master, incoming)
        self.m = [np.full(len(c.labels), 1.0 / len(c.labels)) for c in self.comparisons]

        def pairs(key) -> list[dict]:
            groups: dict = {}
            for m in master:
                if (k := key(m)) is not None:
                    groups.setdefault(k, []).append(m)
            return [compare(r, m) for r in incoming if (k := key(r)) is not None for m in groups.get(k, [])]

        def contact_keys(r: Record) -> list[str]:
            keys = []
            if len(tel := norm_phone(r.phone)) >= 7:
                keys.append(f"tel|{tel[-7:]}")
            if len(local := email_local(r.email)) >= 3:
                keys.append(f"em|{local}")
            return keys

        def contact_pairs() -> list[dict]:
            groups: dict[str, list[Record]] = {}
            for m in master:
                for k in contact_keys(m):
                    groups.setdefault(k, []).append(m)
            out = []
            for r in incoming:
                seen = {m.record_id: m for k in contact_keys(r) for m in groups.get(k, [])}
                out.extend(compare(r, m) for m in seen.values())
            return out

        # Pass B runs first, so pass A can use its ZIP, program, level and entry term as
        # context. Not email or phone: pass A's pairs were picked for sharing those.
        same_dob = lambda r: r.birth_date  # noqa: E731
        self.estimate_m(pairs(same_dob), ["email", "phone", "postal_code", "program", "level", "entry_term"],
                        pass_name="B: same birth date")
        self.estimate_m(contact_pairs(), ["first_name", "last_name", "birth_date"],
                        context=("postal_code", "program", "level", "entry_term"),
                        pass_name="A: shared phone or email")
        # Pass B again, now with the names as context. Without them, a pair that shares only a
        # birth date looks the same whether it is a stranger born that day or the same person
        # who moved and came back for grad school (new phone, ZIP, email, level and term).
        # EM then calls every such pair a non-match and learns "a different ZIP or level never
        # happens to the same person" (m at the floor: -9 bits or worse).
        self.estimate_m(pairs(same_dob), ["email", "phone", "postal_code", "program", "level", "entry_term"],
                        context=("first_name", "last_name"), pass_name="B again: names as context")
        # Prior for a blocked pair = expected matches / blocked pairs. Expected matches come
        # from near-certain rules (as Splink does), scaled up by their guessed recall of 0.8.
        name_dob = lambda r: (clean(r.first_name), clean(r.last_name), r.birth_date)  # noqa: E731
        last_dob_mail = lambda r: (clean(r.last_name), r.birth_date, email_local(r.email))  # noqa: E731
        sure_a = {name_dob(m) for m in master if m.birth_date}
        sure_b = {last_dob_mail(m) for m in master if m.birth_date and email_local(m.email)}
        hits = sum(1 for r in incoming if r.birth_date
                   and (name_dob(r) in sure_a or last_dob_mail(r) in sure_b))
        self.expected_matches = min(len(incoming), hits / 0.8)
        self.prior = float(np.clip(self.expected_matches / max(1, blocked_pairs), 1e-4, 0.5))

    # --- scoring -------------------------------------------------------------------------
    def _weights_matrix(self, X: np.ndarray) -> np.ndarray:
        total = np.full(len(X), math.log2(self.prior / (1 - self.prior)))
        for j in range(len(self.comparisons)):
            col = X[:, j]
            w = np.log2(self.m[j] / self.u[j])
            total += np.where(col >= 0, w[np.clip(col, 0, None)], 0.0)
        return total

    def _prob_matrix(self, X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.power(2.0, -self._weights_matrix(X)))

    def match_probability(self, f: dict) -> float:
        return float(self._prob_matrix(self._matrix([f]))[0])

    def match_weight(self, f: dict) -> float:
        """Total evidence in bits. Unlike the probability it doesn't saturate at 1.0."""
        return float(self._weights_matrix(self._matrix([f]))[0])

    def explain_pair(self, f: dict) -> list[tuple[str, str, float]]:
        """[(comparison, level label, weight in bits)] for one pair."""
        out = [("prior", f"P(match)={self.prior:.4f}", math.log2(self.prior / (1 - self.prior)))]
        for j, c in enumerate(self.comparisons):
            lv = c.level(f)
            if lv is None:
                out.append((c.name, "null (missing)", 0.0))
            else:
                out.append((c.name, c.labels[lv], float(math.log2(self.m[j][lv] / self.u[j][lv]))))
        return out

    def parameters(self) -> list[dict]:
        rows = []
        for j, c in enumerate(self.comparisons):
            for lv, label in enumerate(c.labels):
                m, u = float(self.m[j][lv]), float(self.u[j][lv])
                rows.append({"comparison": c.name, "level": label, "m": m, "u": u,
                             "weight_bits": math.log2(m / u)})
        return rows


class FellegiSunterMatcher:
    name = "fs"

    def __init__(self, upper: float = FS_UPPER, lower: float = FS_LOWER, margin_bits: float = FS_MARGIN_BITS) -> None:
        # margin_bits: the best candidate must beat the runner-up by this many bits
        # (5 bits = 32 times more likely) to be linked automatically.
        self.upper, self.lower, self.margin = upper, lower, margin_bits
        self.model = FellegiSunterModel()

    def fit(self, master: list[Record], incoming: list[Record]) -> dict[str, list[Candidate]]:
        index = BlockIndex(master)
        pairs: dict[str, list[Candidate]] = {}
        feats_all: list[dict] = []
        for r in incoming:
            cands = []
            for m in index.candidates(r):
                f = compare(r, m)
                cands.append(Candidate(master=m, score=0.0, features=f))
                feats_all.append(f)
            pairs[r.record_id] = cands
        self.model.train(master, incoming, blocked_pairs=len(feats_all))
        return pairs

    def rank_one(self, index: BlockIndex, r: Record) -> list[Candidate]:
        """Score one row's candidates with an already trained model."""
        cands = []
        for m in index.candidates(r):
            f = compare(r, m)
            f["match_weight"] = round(self.model.match_weight(f), 2)
            cands.append(Candidate(master=m, score=round(self.model.match_probability(f), 5), features=f))
        cands.sort(key=lambda c: (c.score, c.features["match_weight"]), reverse=True)
        return apply_guards(r, cands, self.upper, self.lower)

    def score_all(self, master: list[Record], incoming: list[Record]) -> dict[str, list[Candidate]]:
        """Fit, then score every blocked pair, best first. No guards yet: those depend on the thresholds."""
        pairs = self.fit(master, incoming)
        for cands in pairs.values():
            for c in cands:
                c.score = round(self.model.match_probability(c.features), 5)
                c.features["match_weight"] = round(self.model.match_weight(c.features), 2)
            cands.sort(key=lambda c: (c.score, c.features["match_weight"]), reverse=True)
        return pairs

    def rank_all(self, master: list[Record], incoming: list[Record]) -> dict[str, list[Candidate]]:
        pairs = self.score_all(master, incoming)
        by_id = {r.record_id: r for r in incoming}
        return {rid: apply_guards(by_id[rid], cands, self.upper, self.lower) for rid, cands in pairs.items()}

    def match(self, master: list[Record], incoming: list[Record]) -> list[Decision]:
        decisions, rest = id_pass(master, incoming)
        ranked = self.rank_all(master, rest)
        for r in rest:
            decisions.append(decide_with_thresholds(r, ranked[r.record_id], self.upper, self.lower,
                                                    self.margin, stage="fs", gap_key="match_weight"))
        return decisions
