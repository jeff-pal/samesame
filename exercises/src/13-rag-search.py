# TITLE: Retrieval: find similar past decisions with n-gram vectors and cosine similarity
# MINUTES: 35
# EXPECT: n_precedents, rebecca_text, demo_text, n_grams, grams_head, nonzero, vector_head, query, top, shared, rebecca_top

# %% [markdown]
# # Exercise 13 · Retrieval: the "R" in RAG
#
# **Goal:** given a row the judge is about to see, find the past review decisions that look most like it.
#
# **You will practice:** character n-grams, hashing into a fixed-size vector, numpy matrix products, and top-k.
#
# **Where we are.** Every time a person settles a gray-zone row, the course app saves the decision as a
# **precedent**: "this incoming row and this registry row: same person" (or different people). Before the judge
# (exercise 12) sees a new row, the app looks up the few precedents most like it and pastes them into the prompt.
# That is **RAG**: retrieval-augmented generation. The model is not retrained; it is shown examples.
#
# **The idea in one line:** turn each text into a vector so that similar spellings land close together. Then
# "most similar" is "largest cosine".
#
# **Analogy:** a librarian who can't read, but can count letter patterns. Ask for "Mech Eng" and she brings every
# card that has `mec`, `ech`, ` eng` on it. She knows nothing about meaning. For names and program codes, that is
# often enough.
#
# Checks: ✅ correct · ❌ wrong · ⏳ not done yet. The full solution is in `solutions/13-rag-search.ipynb`.

# %%
# INCLUDE: _setup.py

# %% [markdown]
# ## Step 1 · The precedents
#
# `precedents.csv` is the store the app has after `ss review --batch 2 --oracle` (the default store starts
# empty): every gray-zone row of batch 2, decided by a simulated perfect reviewer. 🔑 That reviewer reads the
# answer key, so every verdict here is a true answer. A real store holds what real people decided, mistakes included.
#
# One review can write two precedents: "same" for the right candidate and, when the top candidate was wrong,
# "different" for that one (a useful negative example). Run the cell.

# %%
prec = load("precedents.csv")
batch2, registry = load("batch2.csv"), load("registry.csv")
B_BY_ID = {b["record_id"]: b for b in batch2.to_dict("records")}
R_BY_ID = {r["record_id"]: r for r in registry.to_dict("records")}
n_precedents = len(prec)
print(n_precedents, "precedents;", prec.verdict.value_counts().to_dict())
display(prec[["precedent_id", "verdict", "incoming_first_name", "incoming_last_name", "incoming_program",
              "candidate_first_name", "candidate_last_name", "candidate_program"]].head(8))

# %%
check("precedents in the store", n_precedents, "n_precedents")

# %% [markdown]
# What gets searched is not the whole record. Each precedent becomes **one short text**: name and program on both
# sides, joined by `||`:
#
# ```
# Rebecca Harris | BS Biology || Rebecca Schmidt | BS Finance
# ```
#
# **TODO:** write `prec_text(row)` for a row of `prec`. Then `TEXTS` is the list of all of them.

# %%
def prec_text(row: dict) -> str:
    # BEGIN SOLUTION
    return (f"{row['incoming_first_name']} {row['incoming_last_name']} | {row['incoming_program']} || "
            f"{row['candidate_first_name']} {row['candidate_last_name']} | {row['candidate_program']}")
    # END SOLUTION


P = prec.to_dict("records")
TEXTS = [prec_text(p) for p in P]
rebecca_text = next(t for p, t in zip(P, TEXTS) if p["precedent_id"] == "p-00004")
rebecca_text

# %%
check("the text of precedent p-00004", rebecca_text, "rebecca_text", hint="' | ' inside a side, ' || ' between")

# %% [markdown]
# ## Step 2 · Character n-grams
#
# First clean the text the way the matcher does: hyphens become spaces, accents go, lowercase, only `a-z`, `0-9`
# and single spaces stay. `clean` is given. Then pad with **one space at each end**, and cut every substring of
# length 2, then 3, then 4:
#
# ```
# "Mech Eng"  →  " mech eng "  →  " m", "me", "ec", "ch", …,  " me", "mec", …,  " mec", "mech", …
# ```
#
# The padding marks word starts and ends: `" en"` means "a word starting with en".
#
# **TODO:** write `grams(text)`: all 2-grams in order, then all 3-grams, then all 4-grams, of the padded clean text.

# %%
def clean(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").replace("-", " "))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9 ]", "", text.lower())
    return re.sub(r"\s+", " ", text).strip()


NGRAMS = (2, 3, 4)


def grams(text: str) -> list:
    # BEGIN SOLUTION
    t = f" {clean(text)} "
    return [t[j:j + n] for n in NGRAMS for j in range(len(t) - n + 1)]
    # END SOLUTION


demo_text = "Preeya Gupta | UG-ME-BS"
g = grams(demo_text)
n_grams = len(g) if g else None
grams_head = g[:8] if g else None
if g:
    print(repr(f" {clean(demo_text)} "), "→", n_grams, "n-grams:", grams_head, "…")

# %%
check("how many n-grams", n_grams, "n_grams", hint="a text of length L has L-1 2-grams, L-2 3-grams, L-3 4-grams")
check("the first eight", grams_head, "grams_head", hint="2-grams first, in reading order; pad before cutting")

# %% [markdown]
# `|` and `-` vanished: `|` is not a letter, and `-` became a space. So `UG-ME-BS` reads `ug me bs`: three short
# words, each with its own start and end.

# %% [markdown]
# ## Step 3 · Hash the n-grams into a 512-number vector
#
# There are millions of possible n-grams. We don't keep a dictionary of them. Instead each n-gram is **hashed**
# to one of 512 buckets, and the bucket counts it. Two different n-grams can share a bucket (a collision);
# with a few dozen n-grams per text and 512 buckets, that is rare enough not to matter.
#
# Then divide the vector by its length (L2 norm), so every vector has length 1. Long texts don't win just by
# being long, and the dot product of two vectors **is** their cosine similarity.
#
# `bucket` is given. It uses the same hash as the course app (BLAKE2b from Python's `hashlib`, 4 bytes, mod 512),
# so your vectors equal the app's exactly. Any fixed hash would teach the same lesson: what matters is that the same
# n-gram always lands in the same bucket. Python's built-in `hash()` would **not** do: it changes every run.
#
# **TODO:** write `embed(texts)`: an array of shape `(len(texts), DIM)`. For each text, add 1.0 to the bucket of
# each of its n-grams, then divide each row by its norm (use `np.maximum(norm, 1e-9)` to avoid dividing by 0).

# %%
import hashlib

DIM = 512


def bucket(gram: str) -> int:
    return int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=4).digest(), "little") % DIM


def embed(texts: list) -> np.ndarray:
    # BEGIN SOLUTION
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for gram in grams(t):
            out[i, bucket(gram)] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(norms, 1e-9)
    # END SOLUTION


v = embed([demo_text]) if n_grams else None
if v is not None:
    v = v[0]
    nz = np.flatnonzero(v)
    nonzero = int(nz.size)
    vector_head = [[int(i), round(float(v[i]), 4)] for i in nz[:5]]
    print(f"{nonzero} of {DIM} buckets used; length {np.linalg.norm(v):.4f}; first five: {vector_head}")
else:
    nonzero = vector_head = None

# %%
check("buckets in use", nonzero, "nonzero", hint="fewer than the n-gram count if an n-gram repeats or collides")
check("the first five (bucket, value)", vector_head, "vector_head", tol=1e-4, hint="float32 counts, then / norm")

# %% [markdown]
# 63 n-grams, 58 buckets. `"a "` appears twice (Preey**a**, Gupt**a**), and four pairs of different n-grams
# collide: `"gupt"` lands in bucket 48 with `"a "`, so bucket 48 counts 3 (the 0.3464 above). A collision makes
# two unrelated n-grams look alike, a little. With 512 buckets it stays a little.
# The other 454 numbers are 0. The app's `/rag/embed` page shows the same vector for any text you type.

# %% [markdown]
# ## Step 4 · Search: cosine top-k
#
# Preeya Gupta (`b2-0003`) wrote her program as the legacy code `UG-ME-BS`. Her best registry candidate is
# Priya Gupta (`r-0598`), `BS Mechanical Engineering`. The app searches with the **pair**, written like a precedent:
#
# ```
# Preeya Gupta | UG-ME-BS || Priya Gupta | BS Mechanical Engineering
# ```
#
# Search is three lines of numpy:
#
# 1. `sims = PV @ q`: one dot product per precedent (`PV` is the matrix of precedent vectors, `q` the query's).
# 2. Sort, largest first, keep the first `k`.
# 3. Drop hits below `min_similarity` (0.2): a weak hit is noise in the prompt.
#
# **TODO:** write `search(query, k=4, min_similarity=0.2)`. Return a list of `(index into P, similarity)`, best first.
# Use `np.argsort(-sims)` for the order, like the app.

# %%
def query_text(b: dict, r: dict) -> str:
    return f"{b['first_name']} {b['last_name']} | {b['program']} || {r['first_name']} {r['last_name']} | {r['program']}"


PV = embed(TEXTS) if n_grams and TEXTS[0] else None


def search(query: str, k: int = 4, min_similarity: float = 0.2) -> list:
    # BEGIN SOLUTION
    q = embed([query])[0]
    sims = PV @ q
    top = np.argsort(-sims)[:k]
    return [(int(i), float(sims[i])) for i in top if sims[i] >= min_similarity]
    # END SOLUTION


query = query_text(B_BY_ID["b2-0003"], R_BY_ID["r-0598"])
hits = search(query) if PV is not None else None
if hits:
    print("query:", query, "\n")
    for i, sim in hits:
        print(f"{sim:.4f}  {'█' * round(sim * 30):<30} {P[i]['precedent_id']} {P[i]['verdict']:<9} {TEXTS[i]}")
top = [{"precedent_id": P[i]["precedent_id"], "similarity": round(s, 4)} for i, s in hits] if hits else None

# %%
check("Preeya Gupta's top four", top, "top", tol=1e-4, hint="matrix @ query vector; argsort of the negated sims")

# %% [markdown]
# None of the four is about Preeya Gupta. Three are about **mechanical engineering**: `Bachelor of Science in
# Mechanical Engineering`, `BS Mech Eng`, and `GR-ME-MS` → `MS Mechanical Engineering`. The fourth (`BS Data Sci`,
# 0.38) shares little more than `bs` and common letters. The third is the useful one: a reviewer once said a
# legacy `…-ME-…` code and `Mechanical Engineering` belonged to the same person.
# The search found it by letters alone (`me`, ` mech`, `engi`…), not by meaning.
#
# The course app returns the same four, with the same similarities (`GET /api/learn/rag/precedents/b2-0003`,
# with this store loaded). The course tests check that.
#
# A candid note: Fellegi-Sunter links Preeya on its own (probability ≥ 0.995), so the judge never sees her row.
# We searched for her because her legacy code makes the hits easy to read. The rows that do reach the judge are
# in batch 2's gray zone, and those are exactly the rows this store was made from. Step 6 shows what that means.

# %% [markdown]
# ## Step 5 · Why did they match? Shared n-grams
#
# A similarity of 0.58 is a number. The n-grams the two texts share are the reason.
# Count each text's n-grams (`collections.Counter`); the shared ones are the intersection `a & b`
# (a count is the smaller of the two). Order them like the app does, so the most telling come first:
#
# - more weight first: (count in the query) × (count shared);
# - then longer n-grams (length after stripping the padding spaces);
# - then alphabetical.
#
# **TODO:** write `shared_ngrams(query, text, top=10)`.

# %%
from collections import Counter


def shared_ngrams(query: str, text: str, top: int = 10) -> list:
    # BEGIN SOLUTION
    qg = Counter(grams(query))
    both = Counter(grams(text)) & qg
    return sorted(both, key=lambda g: (-qg[g] * both[g], -len(g.strip()), g))[:top]
    # END SOLUTION


shared = shared_ngrams(query, TEXTS[hits[0][0]]) if hits else None
if shared:
    print("best hit:", TEXTS[hits[0][0]])
    print("shared:  ", shared)

# %%
check("the n-grams behind the best hit", shared, "shared", hint="Counter & Counter; sort key (-weight, -length, gram)")

# %% [markdown]
# The two texts share 78 distinct n-grams. Look at the top ten: `"a "`, `" me"`, `"ee"`, `"in"`. Short, common
# letter pairs, weighted up because they repeat. The telling ones, `" mec"`, `"mech"`, `"engi"`, `"chan"`, come
# right after, once each. Be candid about it: a good part of any hashing similarity is common letters that any two
# English texts share. That is why the search drops hits under 0.2, and why `BS Biology` rows show up for
# Rebecca below. The padding spaces matter too: `" mec"` (a word **starting** with mec) is how `BS Mech Eng`
# finds `BS Mechanical Engineering`.

# %% [markdown]
# ## Step 6 · Rebecca Harris meets her own precedent
#
# Rebecca Harris (`b2-0111`) was in batch 2's gray zone, and a reviewer decided her row: not Rebecca Schmidt
# (`r-0315`). Search for that same pair. Run the cell.

# %%
if PV is not None and hits is not None:
    q_rebecca = query_text(B_BY_ID["b2-0111"], R_BY_ID["r-0315"])
    rebecca_hits = search(q_rebecca)
    for i, sim in rebecca_hits:
        print(f"{sim:.4f}  {P[i]['precedent_id']} {P[i]['verdict']:<9} {TEXTS[i]}")
    rebecca_top = [P[i]["precedent_id"] for i, _ in rebecca_hits]
else:
    rebecca_top = None

# %%
check("Rebecca's hits", rebecca_top, "rebecca_top")

# %% [markdown]
# The first hit has similarity 1.0: it is her own decision, word for word. The judge would read
# "Rebecca Harris … vs Rebecca Schmidt …: DIFFERENT people". Next come other Rebeccas and other `BS Biology` rows,
# about 0.5 or less.
#
# Two things to notice:
#
# - **Same text, same vector.** The search can't tell "the same pair again" from "another pair with the same names and
#   programs". Two applicants both called Rebecca Harris, both in `BS Biology`, get the same 1.0.
# - **The text is thin:** names and programs only. With this store loaded (e.g. `ss review --batch 2 --oracle` on a copy
#   of `data/`), batches 3 to 5 search it. Measured with the simulated judge, these precedents change no decision
#   there: the judge already reads codes from the rules, and the store teaches it no new nickname. Chapter 13 shows
#   why.

# %% [markdown]
# **Think:** Preeya Gupta's best hit says `Bachelor of Science in Mechanical Engineering` and `BS Mechanical
# Engineering` were the same person, once. Suppose a gray-zone row shows up with a legacy code the judge cannot read.
# What would a precedent need to contain, beyond what `prec_text` keeps, for it to change the judge's decision on
# that row, and not just appear in the prompt?
