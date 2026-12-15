# TITLE: Model = code + parameters: estimate m and u, weigh evidence in bits
# MINUTES: 40
# EXPECT: n_true_pairs, n_random_pairs, dob_examples, m_dob, u_dob, w_dob, m_term, u_term, w_term, pair_scores

# %% [markdown]
# # Exercise 01 · Model = code + parameters
#
# **Goal:** build the core of a probabilistic matcher by hand. You will *count* how often fields agree for
# true matches and for random pairs, then turn those counts into **evidence measured in bits**.
#
# **The idea in one line:** a field is strong evidence when it agrees often for the same person (**m**)
# and rarely by chance (**u**). Its weight is `log2(m / u)`.
#
# **Analogy:** two strangers sharing a birthday is rare (u is small). The same person "sharing" their own
# birthday is almost certain (m is large). So a birthday match says a lot. An entry-term match doesn't:
# hundreds of applicants start in the same fall.
#
# Run the setup cell, then work through the steps. Checks: ✅ correct · ❌ wrong · ⏳ not done yet.

# %%
# INCLUDE: _setup.py

# %% [markdown]
# ## Step 1 · Two kinds of pairs
#
# - **True pairs:** each batch-2 row next to its true registry row (from the answer key). These are the *same* person.
# - **Random pairs:** a random batch-2 row next to a random registry row. Almost always two *different* people.
#
# **TODO:**
# - `true_pairs`: a list of `(batch_row, registry_row)` for every batch-2 row whose `true_registry_id` is not empty.
#   The rows `B` and `R` below are already plain dicts (`.to_dict("records")`).
# - `random_pairs`: 20 000 pairs. Use `rng = np.random.default_rng(0)` and
#   `rng.integers(0, len(df), size=20_000)` once for batch 2, then once for the registry, in that order.

# %%
registry, batch2, key = load("registry.csv"), load("batch2.csv"), load("answer_key.csv")
B = batch2.to_dict("records")
R = registry.to_dict("records")
R_BY_ID = {r["record_id"]: r for r in R}
TRUE_ID = dict(zip(key.record_id, key.true_registry_id))

# BEGIN SOLUTION
# STARTER: true_pairs = None     # TODO
# STARTER: random_pairs = None   # TODO
true_pairs = [(b, R_BY_ID[TRUE_ID[b["record_id"]]]) for b in B if TRUE_ID[b["record_id"]]]
rng = np.random.default_rng(0)
bi = rng.integers(0, len(B), size=20_000)
ri = rng.integers(0, len(R), size=20_000)
random_pairs = [(B[i], R[j]) for i, j in zip(bi, ri)]
# END SOLUTION
n_true_pairs = len(true_pairs) if true_pairs else None
n_random_pairs = len(random_pairs) if random_pairs else None

# %%
check("true pairs", n_true_pairs, "n_true_pairs", hint="skip rows whose true_registry_id is ''")
check("random pairs", n_random_pairs, "n_random_pairs")

# %% [markdown]
# ## Step 2 · Turn a comparison into a level
#
# A model doesn't compare raw values. It maps each comparison to a small set of **levels**.
#
# Write `dob_level(a, b)` for two birth dates (`"YYYY-MM-DD"` strings):
#
# | Situation | Level |
# |---|---|
# | either one is empty | `None` (no evidence either way) |
# | identical | `"exact"` |
# | same year, day and month swapped (`2003-03-04` vs `2003-04-03`) | `"swapped"` |
# | anything else | `"diff"` |

# %%
DOB_LEVELS = ["diff", "swapped", "exact"]


def dob_level(a: str, b: str):
    # BEGIN SOLUTION
    if not a or not b:
        return None
    if a == b:
        return "exact"
    ya, ma, da = a.split("-")
    yb, mb, db = b.split("-")
    if ya == yb and ma == db and da == mb:
        return "swapped"
    return "diff"
    # END SOLUTION


DOB_EXAMPLES = [("2003-03-04", "2003-03-04"), ("2003-03-04", "2003-04-03"), ("2003-03-04", "2002-03-04"), ("", "2003-03-04")]
dob_examples = [dob_level(a, b) for a, b in DOB_EXAMPLES]
dob_examples

# %%
check("dob_level on examples", lambda: [dob_level(a, b) for a, b in DOB_EXAMPLES], "dob_examples",
      hint="split on '-' and compare the parts")

# %% [markdown]
# ## Step 3 · Estimate m and u by counting
#
# - **m(level)** = share of **true** pairs that land in that level.
# - **u(level)** = share of **random** pairs that land in that level.
#
# Write `level_shares(levels, all_levels)`:
#
# 1. Drop `None` values (missing data is not evidence).
# 2. Count each level. Add **1** to every count (*smoothing*: a level never seen still gets a tiny share, so we never divide by zero).
# 3. Divide by the total, so the shares sum to 1.
#
# Return a dict `{level: share}` with one entry per level in `all_levels`.

# %%
def level_shares(levels: list, all_levels: list) -> dict:
    # BEGIN SOLUTION
    seen = [x for x in levels if x is not None]
    counts = {lvl: 1 + sum(1 for x in seen if x == lvl) for lvl in all_levels}
    total = sum(counts.values())
    return {lvl: c / total for lvl, c in counts.items()}
    # END SOLUTION


def shares_for(pairs, level_fn, all_levels, field):
    if not pairs:
        return None
    levels = [level_fn(a[field], b[field]) for a, b in pairs]
    if all(x is None for x in levels):   # the level function isn't written yet
        return None
    return level_shares(levels, all_levels)


m_dob = shares_for(true_pairs, dob_level, DOB_LEVELS, "birth_date")
u_dob = shares_for(random_pairs, dob_level, DOB_LEVELS, "birth_date")
m_dob, u_dob

# %%
check("m for birth date", m_dob, "m_dob", tol=1e-9, hint="count, add 1, divide by the total")
check("u for birth date", u_dob, "u_dob", tol=1e-9)

# %% [markdown]
# ## Step 4 · From m and u to evidence in bits
#
# The weight of a level is `log2(m / u)`:
#
# - **positive** → evidence the records are the same person
# - **negative** → evidence they're different
# - each **+1 bit** doubles the odds
#
# **TODO:** compute `w_dob = {level: log2(m_dob[level] / u_dob[level])}`.

# %%
# BEGIN SOLUTION
# STARTER: w_dob = None   # TODO: use math.log2
w_dob = {lvl: math.log2(m_dob[lvl] / u_dob[lvl]) for lvl in DOB_LEVELS} if m_dob else None
# END SOLUTION
w_dob

# %%
check("birth date weights (bits)", w_dob, "w_dob", tol=1e-9)

# %% [markdown]
# ## Step 5 · Same recipe, another field: entry term
#
# `entry_term` is the term the person applied to start, like `"Fall 2025"`.
#
# Write `term_level(a, b)` → `"same"` or `"diff"`, then compute `m_term`, `u_term` and `w_term` exactly like
# steps 3 and 4. Entry terms are never missing in this data.

# %%
TERM_LEVELS = ["diff", "same"]


def term_level(a: str, b: str):
    # BEGIN SOLUTION
    return "same" if a == b else "diff"
    # END SOLUTION


m_term = shares_for(true_pairs, term_level, TERM_LEVELS, "entry_term")
u_term = shares_for(random_pairs, term_level, TERM_LEVELS, "entry_term")
# BEGIN SOLUTION
# STARTER: w_term = None   # TODO
w_term = {lvl: math.log2(m_term[lvl] / u_term[lvl]) for lvl in TERM_LEVELS} if m_term else None
# END SOLUTION
w_term

# %%
check("m for entry term", m_term, "m_term", tol=1e-9)
check("u for entry term", u_term, "u_term", tol=1e-9)
check("entry term weights (bits)", w_term, "w_term", tol=1e-9)

# %% [markdown]
# ## Step 6 · Your first model: add up the evidence
#
# The **code** is "add the weight of each field's level". The **parameters** are the weights you just learned.
# Together they are a model.
#
# Write `pair_score(a, b)`: the birth-date weight (0 if the level is `None`) plus the entry-term weight.
# Then look at the scores of 3 true pairs and 3 random pairs.

# %%
def pair_score(a: dict, b: dict) -> float:
    # BEGIN SOLUTION
    lvl = dob_level(a["birth_date"], b["birth_date"])
    return (w_dob[lvl] if lvl else 0.0) + w_term[term_level(a["entry_term"], b["entry_term"])]
    # END SOLUTION


SAMPLE = (true_pairs[:3] + random_pairs[:3]) if true_pairs and random_pairs else []
pair_scores = [pair_score(a, b) for a, b in SAMPLE] if SAMPLE else None
pair_scores

# %%
check("scores for 3 true + 3 random pairs", lambda: [pair_score(a, b) for a, b in SAMPLE] if SAMPLE else None,
      "pair_scores", tol=1e-9)

# %% [markdown]
# ## Think about it
#
# 1. Compare `w_dob["exact"]` with `w_term["same"]`. Why is one so much stronger? (Look at u: many applicants
#    share an entry term, few share a birth date.)
# 2. `w_dob["swapped"]` is strongly positive even though the dates differ. Why does that make sense?
# 3. You used the **answer key** to get m. A real system has no answer key. The `fs` matcher in the course gets
#    m from unlabeled data with the **EM** algorithm, and on this data it lands close to your counts
#    (birth date exact: m ≈ 0.94, u ≈ 0.0022). How close are yours?
# 4. In your own words: which part of `pair_score` is the *code*, and which part are the *parameters*?
