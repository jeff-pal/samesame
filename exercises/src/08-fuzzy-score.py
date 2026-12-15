# TITLE: Fuzzy score: add up the features with weights you choose
# MINUTES: 35
# EXPECT: n_id_linked, part_examples, score_examples, counts, scores

# %% [markdown]
# # Exercise 08 · A hand-weighted fuzzy score
#
# **Goal:** turn the features from exercise 06 into one number per pair, then decide **link**, **new** or **review**.
#
# **You will practice:** dicts of weights, ranking with `sorted`, and scoring a whole batch against the answer key.
#
# **The idea in one line:** each feature gives a part score from 0 to 1. Multiply each part by a weight you pick, add them up, divide by the total weight.
#
# **Analogy:** grading an essay with a rubric. Grammar counts 20%, argument 50%, sources 30%. Someone chose those weights. Change them and the ranking changes.
#
# That "someone chose" is the whole story of this exercise. The score works. But every weight is a guess.
# Exercise 09 learns the weights from the data instead.
#
# Checks: ✅ correct · ❌ wrong · ⏳ not done yet. The full solution is in `solutions/08-fuzzy-score.ipynb`.

# %%
# INCLUDE: _setup.py

# %% [markdown]
# ## Step 1 · The pipeline so far
#
# The next cell is the solved code of exercises 00 (ID pass), 05 (blocking) and 06 (compare). Run it.
#
# - Rows whose `(source_system, source_id)` is already in the registry are linked by the **ID pass**. They skip scoring.
# - Every other row gets a list of **candidates** from blocking.
# - `compare(b, r)` turns one pair into features: `first_sim`, `last_sim`, `dob`, `email`, `phone`, `program`.

# %%
# INCLUDE: _pipeline.py

# %%
n_id_linked = len(ID_LINK)
PAIRS = {"twin": ("b2-0010", "r-0519"), "nickname": ("b2-0057", "r-0548"), "bait": ("b2-0001", "r-0302")}
FEATS = {name: compare(B_BY_ID[b], R_BY_ID[r]) for name, (b, r) in PAIRS.items()}
display(pd.DataFrame(FEATS).T)

# %% [markdown]
# The three pairs from exercise 06. Only the **nickname** pair is the same person.
#
# ## Step 2 · From features to part scores
#
# A weighted sum needs numbers. So map each feature to a **part score** between 0 and 1:
#
# | Part | From | Rule |
# |---|---|---|
# | `name` | `first_sim`, `last_sim` | the average of the two. If one is `None`, use the other. If both are `None`, 0.5 |
# | `dob` | `dob` | `exact` 1.0 · `swapped` 0.7 · `missing` 0.5 · `same_year` 0.0 · `different` 0.0 |
# | `email` | `email` | `equal` 1.0 · `missing` 0.5 · `different` 0.0 |
# | `phone` | `phone` | same as email |
# | `program` | `program` | same as email |
#
# Why 0.5 for missing? A missing value is **no evidence**. It should not push the score up or down. 0.5 sits in the middle.
#
# **TODO:** write `field_parts(f)`. It takes a feature dict and returns `{"name": ..., "dob": ..., "email": ..., "phone": ..., "program": ...}`.

# %%
DOB_PART = {"exact": 1.0, "swapped": 0.7, "missing": 0.5, "same_year": 0.0, "different": 0.0}
EQ_PART = {"equal": 1.0, "missing": 0.5, "different": 0.0}


def field_parts(f: dict) -> dict:
    # BEGIN SOLUTION
    sims = [s for s in (f["first_sim"], f["last_sim"]) if s is not None]
    return {"name": sum(sims) / len(sims) if sims else 0.5,
            "dob": DOB_PART[f["dob"]],
            "email": EQ_PART[f["email"]],
            "phone": EQ_PART[f["phone"]],
            "program": EQ_PART[f["program"]]}
    # END SOLUTION


_parts = {name: field_parts(f) for name, f in FEATS.items()}
part_examples = ({name: {k: round(v, 4) for k, v in p.items()} for name, p in _parts.items()}
                 if all(_parts.values()) else None)
if part_examples:
    display(pd.DataFrame(part_examples).T)

# %%
for name in PAIRS:
    check(f"parts: {name} pair", lambda name=name: (part_examples or {}).get(name), f"part_examples.{name}", tol=1e-4,
          hint="name is the average of first_sim and last_sim; look up the others in DOB_PART and EQ_PART")

# %% [markdown]
# ## Step 3 · The weighted score
#
# Here are starting weights. They are the kind an engineer picks after looking at some data:
# names matter most, then the birth date, then contact details. The program barely counts.
#
# ```
# score = (sum of weight × part) / (sum of weights)
# ```
#
# Dividing by the sum of weights keeps the score between 0 and 1, whatever weights you try later.
#
# **TODO:** write `fuzzy_score(f, weights)`. Round to 4 decimals.

# %%
WEIGHTS = {"name": 0.45, "dob": 0.25, "email": 0.15, "phone": 0.10, "program": 0.05}


def fuzzy_score(f: dict, weights: dict = WEIGHTS):
    # BEGIN SOLUTION
    parts = field_parts(f)
    return round(sum(w * parts[k] for k, w in weights.items()) / sum(weights.values()), 4)
    # END SOLUTION


_scores = {name: fuzzy_score(f) for name, f in FEATS.items()}
score_examples = _scores if all(v is not None for v in _scores.values()) else None
score_examples

# %%
check("scores for the three pairs", score_examples, "score_examples", tol=1e-4,
      hint="multiply each part by its weight, add up, divide by the sum of the weights")

# %% [markdown]
# **Look:** the nickname pair (the same person) scores 0.83. The twin pair (two different people) scores 0.69.
# Only 0.14 apart. Twins share a last name, a birth date and a phone, and a weighted sum adds those up.
# It can't tell that a different first name next to an identical birth date means "sibling".
# Where you put the thresholds decides what happens to both. That is the next step.

# %% [markdown]
# ## Step 4 · Two thresholds: link, new, or review
#
# For each batch row:
#
# 1. **ID pass:** if the row is in `ID_LINK`, link it to that registry row. Done.
# 2. Score every candidate in `CANDS[row id]` with `fuzzy_score(compare(b, r), weights)`. Take the best.
# 3. Best score `>= upper` → **link** to it. Best score `< lower` (or no candidates at all) → **new**.
#    Anything in between → **review**: a person looks.
#
# Two thresholds, not one. The gap between them is the **gray zone**. It costs reviewer time, but it is where
# the hard cases go instead of becoming wrong links.
#
# **TODO:** write `decide(rid, weights, upper, lower)`. Return `("link", registry_id)`, `("new", None)` or `("review", None)`.

# %%
UPPER, LOWER = 0.85, 0.70


def decide(rid: str, weights: dict = WEIGHTS, upper: float = UPPER, lower: float = LOWER):
    # BEGIN SOLUTION
    if rid in ID_LINK:
        return ("link", ID_LINK[rid])
    b = B_BY_ID[rid]
    ranked = sorted(((fuzzy_score(compare(b, R_BY_ID[c]), weights), c) for c in CANDS[rid]), reverse=True)
    if not ranked or ranked[0][0] < lower:
        return ("new", None)
    if ranked[0][0] >= upper:
        return ("link", ranked[0][1])
    return ("review", None)
    # END SOLUTION


def decide_all(weights=WEIGHTS, upper=UPPER, lower=LOWER) -> dict:
    return {b["record_id"]: decide(b["record_id"], weights, upper, lower) for b in B}


decisions = decide_all()
counts = (pd.Series([a for a, _ in decisions.values()]).value_counts().to_dict()
          if all(d is not None for d in decisions.values()) else None)
counts

# %%
check("link / review / new counts", counts, "counts", hint="ID pass first; no candidates means new")

# %% [markdown]
# ## Step 5 · Score against the answer key
#
# Now, and only now, open the answer key. Each decision lands in one box:
#
# | Decision | Truth | Outcome |
# |---|---|---|
# | link to the right row | | **true link** (tp) |
# | link to a wrong row | | **false merge**: two people joined. The worst error. |
# | new | a registry row exists | **duplicate** |
# | review | anything | **review**: a person decides |
#
# - `precision = tp / (tp + false_merges)`: of the links, how many were right? (0.0 if there are no links)
# - `recall = tp / (rows whose truth is a registry row)`: of the real matches, how many did we link?
#
# **TODO:** write `evaluate(decisions)`. Return a dict with `tp, false_merges, duplicates, reviews, precision, recall`.
# Round precision and recall to 4 decimals.

# %%
def evaluate(decisions: dict) -> dict:
    # BEGIN SOLUTION
    tp = fm = dup = rev = 0
    for rid, (action, reg_id) in decisions.items():
        truth = TRUE_ID[rid] or None
        if action == "link":
            tp += reg_id == truth
            fm += reg_id != truth
        elif action == "review":
            rev += 1
        elif truth:
            dup += 1
    known = sum(1 for t in TRUE_ID.values() if t)
    return {"tp": tp, "false_merges": fm, "duplicates": dup, "reviews": rev,
            "precision": round(tp / (tp + fm), 4) if tp + fm else 0.0, "recall": round(tp / known, 4)}
    # END SOLUTION


scores = evaluate(decisions) if counts else None
scores

# %%
for metric in ["tp", "false_merges", "duplicates", "reviews", "precision", "recall"]:
    check(metric, lambda: (scores or {}).get(metric), f"scores.{metric}", tol=1e-4,
          hint="review rows are neither links nor duplicates")

# %% [markdown]
# **Compare with the course app.** Its `fuzzy` matcher uses the same two thresholds (0.85 and 0.70) and gets
# 0 false merges, recall 0.525, 104 duplicates and 166 reviews on this batch.
# Yours makes no false merges either, but links less. The app's score knows more: a phonetic bonus for names
# (Mathew / Matheu), ZIP code, level and entry term, legacy program codes read as programs, and an email with the
# same name part on another domain. Same idea, more features.

# %% [markdown]
# ## Step 6 · Your turn: move the weights
#
# Edit `MY_WEIGHTS` and run the cell. Try raising one weight at a time. No check here.

# %%
MY_WEIGHTS = {"name": 0.45, "dob": 0.25, "email": 0.15, "phone": 0.10, "program": 0.05}
if scores:
    print("defaults:", scores)
    print("yours:   ", evaluate(decide_all(MY_WEIGHTS)))

# %% [markdown]
# Now the systematic version. The next cell raises **each weight by 0.3**, one at a time, and scores the batch
# at the default bars (0.85 / 0.70) and at lower bars (0.65 / 0.50). Read the `false_merges` and `duplicates` columns.

# %%
if scores:
    rows = []
    for bars in [(0.85, 0.70), (0.65, 0.50)]:
        for raised in ["(none)"] + list(WEIGHTS):
            w = {k: v + (0.3 if k == raised else 0.0) for k, v in WEIGHTS.items()}
            rows.append({"bars": f"{bars[0]} / {bars[1]}", "raised": raised, **evaluate(decide_all(w, *bars))})
    display(pd.DataFrame(rows).drop(columns="tp"))

# %% [markdown]
# **Think:** which weight would you raise first, and what breaks? (Hint: at the lower bars, look at what a heavier
# `name` does to `false_merges`. At the default bars, look at what a heavier `email` does to `duplicates`.
# How many rows in the answer key carry an `email_changed` or `email_old` tag?)
#
# **Next:** exercise 09 stops guessing. It learns how much each field is worth from the data, with no answer key.
