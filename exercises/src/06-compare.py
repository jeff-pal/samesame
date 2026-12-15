# TITLE: Compare: turn a candidate pair into features
# MINUTES: 35
# EXPECT: dob_examples, sim_examples, features

# %% [markdown]
# # Exercise 06 · Compare
#
# **Goal:** take one candidate pair and describe it with a few simple **features**. A feature is one answer to one question about the pair.
#
# **You will practice:** string similarity with `rapidfuzz`, date logic, and writing one function that returns a dict.
#
# **The idea in one line:** blocking said "these two might be the same person". Now ask small questions: same first name? Same birthday? Same phone? The answers become evidence.
#
# **Analogy:** a detective doesn't ask "is this the culprit?" in one go. She checks the height, the voice, the coat. Each check is a feature.
#
# Features describe agreement. They don't decide. Deciding is the next stage.
#
# Checks: ✅ correct · ❌ wrong · ⏳ not done yet. The full solution is in `solutions/06-compare.ipynb`.

# %%
# INCLUDE: _setup.py

# %% [markdown]
# ## Step 1 · Load the data and pick three pairs
#
# Each pair is one batch-2 row next to one registry row. The damage tags in the answer key helped us choose them.
# A matcher would never see those tags. We use them here only to build good examples.
#
# | Pair | Batch-2 row | Registry row | Truth |
# |---|---|---|---|
# | **twin** | `b2-0010` Benjamin Wilson | `r-0519` Stephen Wilson | **different people.** Twins: same last name, birth date and phone. |
# | **nickname** | `b2-0057` Beth Moore | `r-0548` Elizabeth Moore | **same person.** Beth is short for Elizabeth. |
# | **bait** | `b2-0001` Will Washington | `r-0302` William Washington | **different people.** A new applicant planted to look like a known one. |
#
# **Run the next cell** to look at the six rows side by side.

# %%
import pandas as pd
from rapidfuzz.distance import JaroWinkler

registry, batch2, key = load("registry.csv"), load("batch2.csv"), load("answer_key.csv")
B_BY_ID = {r["record_id"]: r for r in batch2.to_dict("records")}
R_BY_ID = {r["record_id"]: r for r in registry.to_dict("records")}
PAIRS = {"twin": ("b2-0010", "r-0519"), "nickname": ("b2-0057", "r-0548"), "bait": ("b2-0001", "r-0302")}
SHOW = ["first_name", "last_name", "birth_date", "email", "phone", "program"]
for name, (bid, rid) in PAIRS.items():
    print(f"--- {name}")
    display(pd.DataFrame([B_BY_ID[bid], R_BY_ID[rid]], index=[bid, rid])[SHOW])

# %% [markdown]
# ## Step 2 · Name similarity
#
# Names rarely match letter for letter. **Jaro-Winkler** gives a score from 0 to 1.
# It rewards letters that match in order, and gives a bonus when the starts agree. 1.0 means identical.
#
# ```python
# JaroWinkler.similarity("martha", "marhta")   # 0.96: one swapped pair of letters
# ```
#
# Clean both names first (lowercase, no accents or punctuation), as in exercises 00 and 05.
#
# **TODO:** write `name_sim(a, b)`. Return the Jaro-Winkler similarity of the two cleaned names.

# %%
def clean(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").replace("-", " "))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9 ]", "", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def name_sim(a: str, b: str):
    # BEGIN SOLUTION
    if not clean(a) or not clean(b):
        return None
    return JaroWinkler.similarity(clean(a), clean(b))
    # END SOLUTION


NAME_EXAMPLES = [("Zoë", "Zoe"), ("Beth", "Elizabeth"), ("Smith", "Smyth")]
_sims = [name_sim(a, b) for a, b in NAME_EXAMPLES]
sim_examples = [round(s, 4) for s in _sims] if all(s is not None for s in _sims) else None
sim_examples

# %%
check("name_sim on the examples", sim_examples, "sim_examples", tol=1e-4,
      hint="JaroWinkler.similarity(clean(a), clean(b)). Zoë and Zoe should score 1.0")

# %% [markdown]
# Notice the middle one. `Beth` and `Elizabeth` are the same name in real life, but score low.
# String similarity knows letters, not nicknames. Keep that in mind for the pairs below.

# %% [markdown]
# ## Step 3 · Birth date level
#
# A birth date is one of the strongest signals. But it can be missing, typed with day and month swapped,
# or one digit off. So don't ask "equal or not". Ask **how** they relate. Return one of five levels:
#
# | Level | When |
# |---|---|
# | `missing` | either date is empty |
# | `exact` | the same date |
# | `swapped` | day and month trade places (`2005-03-12` vs `2005-12-03`), same year |
# | `same_year` | not the above, but the same year |
# | `different` | none of the above |
#
# Dates look like `YYYY-MM-DD`. Check the levels in the order of the table.
#
# **TODO:** write `dob_level(a, b)`.

# %%
def dob_level(a: str, b: str) -> str:
    # BEGIN SOLUTION
    if not a or not b:
        return "missing"
    if a == b:
        return "exact"
    ya, ma, da = a.split("-")
    yb, mb, db = b.split("-")
    if ya == yb and ma == db and da == mb:
        return "swapped"
    if ya == yb:
        return "same_year"
    return "different"
    # END SOLUTION


DOB_EXAMPLES = [("2005-03-12", "2005-03-12"), ("2005-03-12", "2005-12-03"), ("2005-03-12", "2005-07-30"),
                ("2005-03-12", "2004-03-12"), ("", "2005-03-12")]
_levels = [dob_level(a, b) for a, b in DOB_EXAMPLES]
dob_examples = _levels if all(_levels) else None
dob_examples

# %%
check("dob_level on the examples", dob_examples, "dob_examples", hint="missing, then exact, then swapped, then same_year")

# %% [markdown]
# ## Step 4 · Email, phone, program and the whole comparison
#
# Three more features. Each returns `"equal"`, `"different"` or `"missing"`:
#
# - **email:** compare the full address, lowercase.
# - **phone:** compare digits only. `(832) 555-0145` equals `832-555-0145`.
# - **program:** compare the program text as written, lowercase.
#
# **Missing is not different.** An empty email tells you nothing. A different email tells you something.
#
# **TODO:** write `compare(b, r)`. It takes a batch row and a registry row (dicts) and returns a dict with keys
# `first_sim`, `last_sim`, `dob`, `email`, `phone`, `program`.
# Round the two similarities to 4 decimals. If a name is empty, its similarity is `None`.

# %%
def compare(b: dict, r: dict) -> dict:
    # BEGIN SOLUTION
    def same(x: str, y: str) -> str:
        if not x or not y:
            return "missing"
        return "equal" if x == y else "different"

    def rounded(v):
        return None if v is None else round(v, 4)

    return {
        "first_sim": rounded(name_sim(b["first_name"], r["first_name"])),
        "last_sim": rounded(name_sim(b["last_name"], r["last_name"])),
        "dob": dob_level(b["birth_date"], r["birth_date"]),
        "email": same(b["email"].lower(), r["email"].lower()),
        "phone": same(re.sub(r"\D", "", b["phone"]), re.sub(r"\D", "", r["phone"])),
        "program": same(b["program"].lower(), r["program"].lower()),
    }
    # END SOLUTION


features = {name: compare(B_BY_ID[bid], R_BY_ID[rid]) for name, (bid, rid) in PAIRS.items()}
if not all(features.values()):
    features = None
if features:
    display(pd.DataFrame(features).T)

# %%
for name in PAIRS:
    check(f"features: {name} pair", lambda name=name: (features or {}).get(name), f"features.{name}", tol=1e-4,
          hint="similarities rounded to 4 decimals; email, phone and program are equal / different / missing")

# %% [markdown]
# ## Step 5 · Explore: read the table
#
# Run the cell below. It adds the **true** twin pair: Benjamin Wilson's batch row against his own registry row `r-0518`.
# Same person, so it should look like a match. Does it?

# %%
if features:
    same_twin = compare(B_BY_ID["b2-0010"], R_BY_ID["r-0518"])
    display(pd.DataFrame({"twin: other sibling (r-0519)": features["twin"], "twin: same person (r-0518)": same_twin}))

# %% [markdown]
# **Think about it**
#
# 1. **Which feature separates the twin pair, and which one fools you?** Look at last name, birth date and phone: they all agree.
#    What is left? Is it reliable? (Hint: look at the same-person column too.)
# 2. The nickname pair is a true match, yet `first_sim` is low. Which other features rescue it?
# 3. In the bait pair, `first_sim` is high but the pair is **not** a match. Which feature warns you?
# 4. Email is `different` for the same person in the last table. Why can't "email differs" be a hard no?
#
# **Next:** exercise 08 turns these features into a score and decides link, new or review.
