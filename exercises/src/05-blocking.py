# TITLE: Blocking: find candidate pairs without comparing everyone
# MINUTES: 35
# EXPECT: n_pairs_all, key_examples, n_index_keys, n_pairs_blocked, reduction, recall, avg_candidates

# %% [markdown]
# # Exercise 05 · Blocking
#
# **Goal:** shrink the number of pairs to compare, without losing the true matches.
#
# **You will practice:** text cleanup, phonetic codes, dictionaries as inverted indexes, and set logic.
#
# **The idea in one line:** don't compare every new row with every known person. Compare only rows that share at least one cheap **key**.
#
# **Analogy:** you lost a friend at a festival. You don't check every face. You check the people near the stage you last saw them at. A key is a "stage". A friend might be at the wrong stage, so you check several stages at once.
#
# **The math of the problem**
#
# - The registry has 600 people. Batch 2 has 605 rows.
# - Comparing all pairs is 600 × 605 = 363,000 comparisons.
# - Real systems have millions of rows. All-pairs is impossible there. Blocking is how it stays fast.
#
# Checks: ✅ correct · ❌ wrong · ⏳ not done yet. The full solution is in `solutions/05-blocking.ipynb`.

# %%
# INCLUDE: _setup.py

# %% [markdown]
# ## Step 1 · Load the data and clean names
#
# Blocking keys must survive small damage: accents, case, punctuation. So clean first.
# This is the `clean` from exercise 00, plus one change: a hyphen becomes a space, so `Johnson-Lee` gives two words.
#
# The answer key is used **only** at the end, to score the blocking. Keys never read it.

# %%
import jellyfish

registry, batch2, key = load("registry.csv"), load("batch2.csv"), load("answer_key.csv")


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").replace("-", " "))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9 ]", "", text.lower())
    return re.sub(r"\s+", " ", text).strip()


print(clean("José O'Brien"), "|", clean("Johnson-Lee"), "|", clean("ZOË"))

# %% [markdown]
# ## Step 2 · Make blocking keys for one row
#
# One row gives **several** keys. Two rows are candidates if they share **any** key.
# Each key is a short text. Its prefix says which kind it is.
#
# | Kind | Prefix | How | Why it helps |
# |---|---|---|---|
# | Sounds-like name | `ph:` | `jellyfish.metaphone(word)` for each word in first and last name | survives typos and spelling variants |
# | Name start + birth year | `pre:` | first 3 letters of the last name + `\|` + birth year | survives first-name changes and nicknames (see note below) |
# | Email name | `em:` | the part before `@`, lowercase, only if 3+ characters | same person often keeps one email |
# | Phone tail | `tel:` | the last 7 digits | survives a different area code |
#
# **Note on `pre:`.** The app's version emits a `pre:` key for **every** name word, first names too. Ours uses only the last name, on purpose.
# That is narrower: fewer pairs, and nicknames can't break it. The cost: a changed last name (marriage, a cut compound name) loses this key.
#
# Skip any key whose input is missing. An empty phone must not make a key that every blank row shares.
#
# **Think first:** `metaphone("Stephen")` and `metaphone("Steven")` give the same code. Try it in a cell.
#
# **TODO:** write `block_keys(row)`. It takes one row (a dict) and returns a **set** of key strings.

# %%
def block_keys(row: dict) -> set:
    # BEGIN SOLUTION
    keys = set()
    first, last = clean(row["first_name"]), clean(row["last_name"])
    for word in (first + " " + last).split():
        code = jellyfish.metaphone(word)
        if code:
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
    # END SOLUTION


B = batch2.to_dict("records")
R = registry.to_dict("records")
B_BY_ID = {b["record_id"]: b for b in B}
R_BY_ID = {r["record_id"]: r for r in R}

# Beth Moore (new batch) and Elizabeth Moore (registry) are the same person.
EX_B, EX_R = B_BY_ID["b2-0057"], R_BY_ID["r-0548"]
_kb, _kr = block_keys(EX_B), block_keys(EX_R)
key_examples = [sorted(_kb), sorted(_kr)] if _kb and _kr else None
key_examples

# %%
check("keys for b2-0057 and r-0548", key_examples, "key_examples",
      hint="one `ph:` per name word, then pre:, em:, tel:. Sorted, no duplicates")

# %% [markdown]
# **Look:** `Beth` and `Elizabeth` share no sounds. But the last name, the email name and the phone tail match.
# Run the next cell to see which keys the two rows share. One shared key is enough to make them candidates.

# %%
if key_examples:
    print("shared keys:", sorted(set(key_examples[0]) & set(key_examples[1])))

# %% [markdown]
# ## Step 3 · Build an inverted index over the registry
#
# An **inverted index** flips the table. Instead of "row → keys", it stores "key → rows that have it".
# It works like the index at the back of a book: look up a word, get the pages.
#
# **TODO:** write `build_index(rows)`. It returns a dict `{key: [record_id, ...]}` over the registry rows.

# %%
def build_index(rows: list) -> dict:
    # BEGIN SOLUTION
    index: dict = {}
    for row in rows:
        for k in block_keys(row):
            index.setdefault(k, []).append(row["record_id"])
    return index
    # END SOLUTION


index = build_index(R)
n_index_keys = len(index) if index else None
n_index_keys

# %%
check("distinct keys in the index", n_index_keys, "n_index_keys", hint="one dict entry per distinct key")

# %% [markdown]
# Some keys are crowded. Run the next cell: it shows the 5 biggest "stages".
# A giant block means many comparisons for little gain. That is the cost side of blocking.

# %%
if index:
    biggest = sorted(index.items(), key=lambda kv: -len(kv[1]))[:5]
    for k, ids in biggest:
        print(f"{k:<14} {len(ids)} registry rows")

# %% [markdown]
# ## Step 4 · Candidates for every new row
#
# For each batch-2 row: compute its keys, look each up in the index, and take the **union** of the registry ids.
# A candidate is a registry row worth comparing. It is not yet a match.
#
# **TODO:** write `candidates(batch, index, use=None)`. It returns `{batch record_id: set of registry ids}`.
# `use` is an optional tuple of key prefixes (like `("ph:", "em:")`). When given, ignore keys of other kinds.
# You will use `use` in step 6.

# %%
def candidates(batch: list, index: dict, use=None) -> dict:
    # BEGIN SOLUTION
    out = {}
    for row in batch:
        found = set()
        for k in block_keys(row):
            if use is None or k.startswith(tuple(use)):
                found.update(index.get(k, ()))
        out[row["record_id"]] = found
    return out
    # END SOLUTION


cands = candidates(B, index) if index else None

# %% [markdown]
# ## Step 5 · Score the blocking
#
# Blocking has **two** goals that pull against each other:
#
# | Measure | Meaning | Want |
# |---|---|---|
# | pairs | candidate pairs kept (sum of candidate-set sizes) | small |
# | reduction | `1 - pairs / all pairs` | near 1 |
# | recall | of rows whose true person is in the registry, how many have that person among the candidates? | near 1 |
# | avg candidates | pairs / number of batch rows | small |
#
# Recall matters most. A true match that blocking drops can **never** be found later. Every stage after this is blind to it.
#
# New applicants (empty `true_registry_id`) have no match to lose. They don't count in recall.
#
# **TODO:** first set `n_pairs_all`: the number of pairs without blocking (every registry row times every batch-2 row).
# Then write `score_blocking(cands)`. Return a dict with `pairs`, `reduction`, `recall`, `avg_candidates`.

# %%
# BEGIN SOLUTION
# STARTER: n_pairs_all = None   # TODO: every registry row times every batch row
n_pairs_all = len(registry) * len(batch2)
# END SOLUTION
TRUE_ID = dict(zip(key.record_id, key.true_registry_id))


def score_blocking(cands: dict) -> dict:
    # BEGIN SOLUTION
    pairs = sum(len(v) for v in cands.values())
    known = [rid for rid, t in TRUE_ID.items() if t]
    kept = sum(TRUE_ID[rid] in cands.get(rid, set()) for rid in known)
    return {"pairs": pairs, "reduction": 1 - pairs / n_pairs_all, "recall": kept / len(known),
            "avg_candidates": pairs / len(cands)}
    # END SOLUTION


blocking = score_blocking(cands) if cands else None
n_pairs_blocked = blocking["pairs"] if blocking else None
reduction = round(blocking["reduction"], 4) if blocking else None
recall = round(blocking["recall"], 4) if blocking else None
avg_candidates = round(blocking["avg_candidates"], 1) if blocking else None
print("pairs without blocking:", n_pairs_all)
blocking

# %%
check("pairs without blocking", n_pairs_all, "n_pairs_all", hint="600 × 605")
check("pairs with blocking", n_pairs_blocked, "n_pairs_blocked", hint="add up the candidate set sizes")
check("reduction", reduction, "reduction", tol=1e-4)
check("blocking recall", recall, "recall", tol=1e-4, hint="only rows with a true registry row; is it in their candidates?")
check("average candidates per row", avg_candidates, "avg_candidates", tol=0.05)

# %% [markdown]
# The app's own blocking uses the same four kinds of key. It lands in the same ballpark:
# about 27 candidates per row, with recall near 1. Your version is simpler (for one, its `pre:` key uses only the last name), so expect close, not identical, numbers.

# %% [markdown]
# ## Step 6 · Your turn: what does each key buy?
#
# Run the cell. It rebuilds the candidates using **one kind of key at a time**, then **all but one**.
# Read both tables. No check here.

# %%
if cands:
    kinds = {"ph:": "sounds-like name", "pre:": "name start + year", "em:": "email name", "tel:": "phone tail"}
    rows = []
    for p, label in kinds.items():
        only = score_blocking(candidates(B, index, use=(p,)))
        without = score_blocking(candidates(B, index, use=tuple(q for q in kinds if q != p)))
        rows.append({"key": label, "alone: pairs": only["pairs"], "alone: recall": round(only["recall"], 3),
                     "dropped: pairs": without["pairs"], "dropped: recall": round(without["recall"], 3)})
    display(pd.DataFrame(rows))

# %% [markdown]
# **Think about it**
#
# 1. **Which key would you drop first, and what would it cost?** Use both columns. A key that adds many pairs but little recall is a candidate to drop.
# 2. Which rows does each key lose? (Hint: a changed email breaks `em:`. A moved applicant breaks `tel:`. What breaks `pre:`?)
# 3. Why is a true match lost by blocking worse than one lost by the later scoring stage?
# 4. In a pool of 10 million people, would you rather block on first-name sounds alone, or on last-name start + birth year? Why?
#
# **Next:** exercise 06 compares the pairs blocking hands you, feature by feature.
