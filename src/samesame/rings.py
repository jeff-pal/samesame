"""Ring detection: many "new applicants" who share one phone are one actor, not many people.

Pairwise matching calls each ghost applicant "new", and it is right: no two of them are the
same person. The signal only shows up in the group. So this stage runs after matching:

1. Each row (registry plus one batch) is a node.
2. Two rows that share a contact key (same phone digits, same ZIP, same email) get an edge.
3. Union-find turns the edges into connected components: groups of rows tied by contact details.
4. A component is flagged when it holds at least `min_people` distinct people and a batch row.

Rows, not people, would mislead: a registry row and its batch duplicate share a phone for a
good reason, and so does a household (twins, a parent and a child). Those groups hold 2-3
people. A ring of a dozen invented names behind one phone does not.

People rule: we reuse the matcher's answer instead of guessing from names. The registry holds
one row per person, and a batch holds one row per person. So the people in a component are its
registry rows, plus its batch rows that the matcher did NOT link to a registry row in the same
component (a link means "already counted"). A batch row left as new or review is its own person.
By default the decisions come from Fellegi-Sunter (`fs`); callers can pass their own.

Honest limit: a duplicate the matcher missed (left as new or review) counts twice. With `fs` this
is rare: rows that share a phone with their registry row are the easy links.

Flagged rows are meant for review; nothing here queues them. The stage never rejects anyone: a large family or a shared dorm phone
can be legitimate, and a false accusation is worse than a missed ring (precision over recall).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

from .models import Action, Decision, Record, Truth
from .normalize import norm_phone

# contact key -> how to normalize it. Empty results are never keys.
KEY_FUNCS = {
    "phone": lambda r: norm_phone(r.phone),                 # digits only: (646) 555-0166 -> 6465550166
    "zip": lambda r: (r.postal_code or "").strip(),
    "email": lambda r: (r.email or "").strip().lower(),     # exact, lowercased
}
KEYS = tuple(KEY_FUNCS)
MIN_PEOPLE_RANGE = (2, 50)


def check_options(keys: Iterable[str], min_people: int) -> tuple[str, ...]:
    """Validate the ring options before any work. Returns the keys in KEYS order, without repeats.

    Raises ValueError with a readable message (the CLI prints it, the API answers 422 with it).
    """
    lo, hi = MIN_PEOPLE_RANGE
    if not lo <= min_people <= hi:
        raise ValueError(f"min_people must be between {lo} and {hi}, got {min_people}")
    keys = tuple(keys)
    if not keys or set(keys) - set(KEYS):
        raise ValueError(f"keys must be some of {', '.join(KEYS)}, got {', '.join(keys) or 'none'}")
    return tuple(k for k in KEYS if k in keys)


def contact_keys(record: Record, keys: tuple[str, ...]) -> list[tuple[str, str]]:
    """Normalized contact values of one row, e.g. [("phone", "6465550166")]. Empty values are skipped."""
    out = []
    for k in keys:
        if k not in KEY_FUNCS:
            raise ValueError(f"unknown key {k!r}; use one of {', '.join(KEYS)}")
        v = KEY_FUNCS[k](record)
        if v:
            out.append((k, v))
    return out


class UnionFind:
    """Disjoint sets: each element points to a parent; the root of the chain names the group.

    Union by rank is left out on purpose: path compression alone keeps the chains short
    enough for a few thousand rows, and the code stays readable.
    """

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while x != root:  # path compression: point every row on the way straight at the root
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)

    def groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for x in self.parent:
            out[self.find(x)].append(x)
        return dict(out)


def show_key(key: tuple[str, str]) -> str:
    """("phone", "6465550166") -> "phone (646) 555-0166"."""
    kind, v = key
    if kind == "phone" and len(v) == 10:
        v = f"({v[:3]}) {v[3:6]}-{v[6:]}"
    return f"{kind} {v}"


def fs_decisions(registry: list[Record], batch_rows: list[Record]) -> list[Decision]:
    """The default matcher answer: Fellegi-Sunter. Never reads truth.json."""
    from .matchers.fellegi_sunter import FellegiSunterMatcher
    return FellegiSunterMatcher().match(registry, batch_rows)


def count_people(members: list[str], registry_ids: set[str], links: dict[str, str]) -> int:
    """Registry rows, plus batch rows not linked to a registry row inside this component."""
    inside = set(members)
    return sum(1 for m in members if m in registry_ids or links.get(m) not in inside)


@dataclass
class Component:
    rows: list[str]                      # record ids, registry and batch
    people: int
    keys_shared: list[tuple[str, str]]   # keys held by two or more rows, most-held first
    batch_rows: list[str]
    flagged: bool
    reason: str = ""                     # "shares phone (646) 555-0166 with 11 other applicants in this batch"


@dataclass
class RingReport:
    components: list[Component]          # size >= 2, largest first
    flagged_rows: list[str]              # batch rows only
    params: dict = field(default_factory=dict)
    batch_ids: list[str] = field(default_factory=list, repr=False)  # every batch row, for the metrics


def _reason(shared: list[tuple[str, str]], batch_keys: dict[str, list[tuple[str, str]]],
            registry_keys: list[list[tuple[str, str]]]) -> str:
    """ "shares phone (646) 555-0166 with 11 other applicants in this batch".

    Names the shared key most batch rows hold (ties: most-held overall), and counts only the
    rows that hold it, not every row the chain pulled in. With no other batch row holding it,
    names the registry rows instead.
    """
    held = {k: sum(k in ks for ks in batch_keys.values()) for k in shared}
    key = max(shared, key=lambda k: held[k])   # max keeps the first of equals: shared is most-held first
    n = held[key] - 1
    if n <= 0:
        r = sum(key in ks for ks in registry_keys)
        return f"shares {show_key(key)} with {r} applicant{'' if r == 1 else 's'} already in the registry"
    return f"shares {show_key(key)} with {n} other applicant{'' if n == 1 else 's'} in this batch"


def find_rings(registry: list[Record], batch_rows: list[Record], keys: tuple[str, ...] = ("phone",),
               min_people: int = 5, decisions: list[Decision] | None = None) -> RingReport:
    """Group rows that share contact keys; flag groups with at least `min_people` people and a batch row.

    `decisions` is the matcher's answer for `batch_rows` (one per row); None runs `fs`.
    """
    keys = check_options(keys, min_people)
    if decisions is None:
        decisions = fs_decisions(registry, batch_rows)
    links = {d.record_id: d.master_id for d in decisions if d.action == Action.LINK and d.master_id}
    rows = {r.record_id: r for r in [*registry, *batch_rows]}
    registry_ids = {r.record_id for r in registry}
    batch_ids = {r.record_id for r in batch_rows}

    uf = UnionFind()
    first_with: dict[tuple[str, str], str] = {}  # key -> first row seen with it
    holders: dict[tuple[str, str], int] = defaultdict(int)
    for rid, r in rows.items():
        uf.find(rid)
        for key in contact_keys(r, keys):
            holders[key] += 1
            if key in first_with:
                uf.union(rid, first_with[key])
            else:
                first_with[key] = rid

    components = []
    for members in uf.groups().values():
        if len(members) < 2:
            continue
        people = count_people(members, registry_ids, links)
        in_batch = [m for m in members if m in batch_ids]
        shared = sorted({k for m in members for k in contact_keys(rows[m], keys) if holders[k] > 1},
                        key=lambda k: (-holders[k], k))
        flagged = people >= min_people and bool(in_batch)
        reason = _reason(shared, {m: contact_keys(rows[m], keys) for m in in_batch},
                         [contact_keys(rows[m], keys) for m in members if m in registry_ids]) if flagged else ""
        components.append(Component(rows=members, people=people, keys_shared=shared,
                                    batch_rows=in_batch, flagged=flagged, reason=reason))
    components.sort(key=lambda c: (-c.people, -len(c.rows), c.rows[0]))
    flagged = [m for c in components if c.flagged for m in c.batch_rows]
    return RingReport(components, flagged, {"keys": list(keys), "min_people": min_people},
                      [r.record_id for r in batch_rows])


def ring_metrics(report: RingReport, truth: dict[str, Truth]) -> dict:
    """Flags against truth.json ring_id. Precision is None with no flags; recall is None with no ring."""
    ring = {rid for rid in report.batch_ids if truth[rid].ring_id}
    flagged = set(report.flagged_rows)
    hits = len(ring & flagged)
    return {"ring_rows_true": len(ring), "flagged": len(flagged), "true_positives": hits,
            "precision": hits / len(flagged) if flagged else None,
            "recall": hits / len(ring) if ring else None}
