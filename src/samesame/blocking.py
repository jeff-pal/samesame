"""Stage 2: block.

Comparing every incoming application with every registry record is n x m pairs.
Blocking puts records into buckets by cheap keys and only compares records that
share a bucket. A record gets several keys, so one damaged field doesn't hide
the true match:

- ph|<metaphone> of each name part     (survives typos, phonetic spellings, swapped
                                         or family-name-first order, hyphen/compound cuts)
- pre|<3 letters>|<birth year>          (survives a nickname or a changed phonetic code)
- em|<email local part>                 (same mailbox on another domain; survives a name change)
- tel|<last 7 phone digits>             (survives a name change and a missing email)

Applicants have no natural partition, so keys are global.
The price of blocking is recall: if the true match shares no key, no later stage
can find it. The eval reports this as "blocking recall".
"""

from __future__ import annotations

from collections import defaultdict

from .models import Record
from .normalize import email_local, name_words, norm_phone, phonetic


def block_keys(r: Record) -> set[str]:
    keys: set[str] = set()
    parts = {w for t in (r.first_name, r.last_name) for w in name_words(t)}
    for p in parts:
        if ph := phonetic(p):
            keys.add(f"ph|{ph}")
        if len(p) >= 3 and r.birth_date:
            keys.add(f"pre|{p[:3]}|{r.birth_date.year}")
    if len(local := email_local(r.email)) >= 3:
        keys.add(f"em|{local}")
    if len(tel := norm_phone(r.phone)) >= 7:
        keys.add(f"tel|{tel[-7:]}")
    return keys


class BlockIndex:
    """Inverted index over the registry: key -> registry records."""

    def __init__(self, master: list[Record]) -> None:
        self.by_key: dict[str, list[Record]] = defaultdict(list)
        self.by_id = {m.record_id: m for m in master}
        for m in master:
            for k in block_keys(m):
                self.by_key[k].append(m)

    def candidates(self, r: Record) -> list[Record]:
        seen: dict[str, Record] = {}
        for k in sorted(block_keys(r)):   # sorted: a set's order changes with PYTHONHASHSEED, and tie order matters
            for m in self.by_key.get(k, ()):
                seen[m.record_id] = m
        return list(seen.values())


def candidate_pairs(master: list[Record], incoming: list[Record]) -> dict[str, list[Record]]:
    index = BlockIndex(master)
    return {r.record_id: index.candidates(r) for r in incoming}
