# The pipeline so far: the ID pass (exercise 00), blocking (05) and compare (06), as solved there.
# Run this cell. You don't need to edit it. It defines:
#   registry, batch2, key   the three CSVs           B, R          their rows as dicts
#   B_BY_ID, R_BY_ID        row lookup by record_id   TRUE_ID       batch id -> true registry id ('' = new)
#   ID_LINK                 batch id -> registry id, for rows the ID pass links (they skip scoring)
#   CANDS                   batch id -> sorted list of candidate registry ids (from blocking)
#   compare(b, r)           the features of one pair (exercise 06)
import jellyfish
from rapidfuzz.distance import JaroWinkler

registry, batch2, key = load("registry.csv"), load("batch2.csv"), load("answer_key.csv")
B, R = batch2.to_dict("records"), registry.to_dict("records")
B_BY_ID, R_BY_ID = {b["record_id"]: b for b in B}, {r["record_id"]: r for r in R}
TRUE_ID = dict(zip(key.record_id, key.true_registry_id))


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").replace("-", " "))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9 ]", "", text.lower())
    return re.sub(r"\s+", " ", text).strip()


# --- 00 · ID pass: a known (source_system, source_id) pair links at once -------------------
_known = {(s, sid): r["record_id"] for r in R for s in SYSTEMS if (sid := r[f"{s}_id"])}
ID_LINK = {b["record_id"]: _known[(b["source_system"], b["source_id"])]
           for b in B if b["source_id"] and (b["source_system"], b["source_id"]) in _known}


# --- 05 · blocking: rows that share any cheap key become candidates ------------------------
def block_keys(row: dict) -> set:
    keys = set()
    first, last = clean(row["first_name"]), clean(row["last_name"])
    for word in (first + " " + last).split():
        if code := jellyfish.metaphone(word):
            keys.add("ph:" + code)
    year = row["birth_date"][:4]
    if last and year:
        keys.add(f"pre:{last.replace(' ', '')[:3]}|{year}")
    local = row["email"].split("@")[0].lower() if "@" in row["email"] else ""
    if len(local) >= 3:
        keys.add("em:" + local)
    digits = re.sub(r"\D", "", row["phone"])
    if len(digits) >= 7:
        keys.add("tel:" + digits[-7:])
    return keys


_index: dict = {}
for _r in R:
    for _k in block_keys(_r):
        _index.setdefault(_k, []).append(_r["record_id"])
CANDS = {b["record_id"]: sorted({rid for k in block_keys(b) for rid in _index.get(k, ())}) for b in B}


# --- 06 · compare: a few features per pair ------------------------------------------------
def name_sim(a: str, b: str):
    if not clean(a) or not clean(b):
        return None
    return JaroWinkler.similarity(clean(a), clean(b))


def dob_level(a: str, b: str) -> str:
    if not a or not b:
        return "missing"
    if a == b:
        return "exact"
    ya, ma, da = a.split("-")
    yb, mb, db = b.split("-")
    if ya == yb and ma == db and da == mb:
        return "swapped"
    return "same_year" if ya == yb else "different"


def compare(b: dict, r: dict) -> dict:
    def same(x: str, y: str) -> str:
        return "missing" if not x or not y else ("equal" if x == y else "different")

    def rounded(v):
        return None if v is None else round(v, 4)

    return {"first_sim": rounded(name_sim(b["first_name"], r["first_name"])),
            "last_sim": rounded(name_sim(b["last_name"], r["last_name"])),
            "dob": dob_level(b["birth_date"], r["birth_date"]),
            "email": same(b["email"].lower(), r["email"].lower()),
            "phone": same(re.sub(r"\D", "", b["phone"]), re.sub(r"\D", "", r["phone"])),
            "program": same(b["program"].lower(), r["program"].lower())}


print(f"{len(B)} batch rows · {len(ID_LINK)} linked by ID · "
      f"{sum(len(CANDS[b]) for b in CANDS if b not in ID_LINK)} candidate pairs for the rest")
