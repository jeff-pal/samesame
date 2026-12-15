# TITLE: Meet the data: build the exact matcher and score it
# MINUTES: 35
# EXPECT: counts, has_id, linked_by_id, blind_linked, blind_wrong, clean_examples, n_predictions, n_linked, scores

# %% [markdown]
# # Exercise 00 · Meet the data
#
# **Goal:** load a messy batch of applicants, build the simplest matcher (`exact`) yourself, and measure how good it is.
#
# **You will practice:** reading CSVs with pandas, writing small functions, and computing precision and recall.
#
# **How this notebook works**
#
# 1. Read each step. Write your code where you see `# TODO`.
# 2. Run the cell, then run the **check** cell under it.
#    - ✅ correct · ❌ wrong (with a hint) · ⏳ not done yet
# 3. Stuck? The full solution is in `solutions/00-meet-the-data.ipynb`. Try first!
#
# Everything you need is in this notebook and the `data/` folder. No other code from the course is used.

# %%
# INCLUDE: _setup.py

# %% [markdown]
# ## Step 1 · Load the three files
#
# | File | What it is |
# |---|---|
# | `registry.csv` | People the university already knows (clean). One row per person. |
# | `batch2.csv` | Today's batch, from the old records system (`legacy_sis`). Damaged: typos, nicknames, missing or changed IDs… |
# | `answer_key.csv` | For each batch-2 row: the registry row it truly belongs to (`true_registry_id`, empty if it's a new person) and the damage done to it. **A matcher must never read this.** We only use it for scoring. |
#
# A registry row also keeps every ID other systems gave that person: `crm_id`, `common_app_id`,
# `test_scores_id`, `legacy_sis_id` (empty = that system never sent them). This is the **crosswalk**.
#
# **TODO:** load each file with `load("registry.csv")` etc. and put the three row counts in a dict.

# %%
# BEGIN SOLUTION
# STARTER: registry = batch2 = key = None   # TODO: use load(...)
# STARTER: counts = None                     # TODO: {"registry": ..., "batch2": ..., "answer_key": ...}
registry = load("registry.csv")
batch2 = load("batch2.csv")
key = load("answer_key.csv")
counts = {"registry": len(registry), "batch2": len(batch2), "answer_key": len(key)}
# END SOLUTION
counts

# %%
check("row counts", counts, "counts", hint="use len(dataframe)")

# %% [markdown]
# Look at a few rows. Compare a batch-2 row with its true registry row. What changed?

# %%
if batch2 is not None:
    display(batch2.head(5))

# %% [markdown]
# ## Step 2 · How far does the ID get us?
#
# Each row may carry a `source_id`: the ID that **its** system (`source_system`) gave the person.
# The cheapest matcher is: *same system and same ID → same person*.
#
# **TODO:**
# - `has_id`: how many batch-2 rows have a non-empty `source_id`?
# - `linked_by_id`: how many batch-2 rows have a `(source_system, source_id)` pair that **is in the registry crosswalk**?
#   A registry row with `legacy_sis_id = "123"` holds the pair `("legacy_sis", "123")`.

# %%
# BEGIN SOLUTION
# STARTER: has_id = None         # TODO
# STARTER: linked_by_id = None   # TODO (hint: build a set of (system, id) pairs from the four *_id columns)
known_pairs = {(system, sid) for system in SYSTEMS for sid in registry[f"{system}_id"] if sid}
has_id = int((batch2.source_id != "").sum())
linked_by_id = sum((r.source_system, r.source_id) in known_pairs for r in batch2.itertuples() if r.source_id)
# END SOLUTION
has_id, linked_by_id

# %%
check("rows with a source_id", has_id, "has_id", hint="compare the column with ''")
check("rows linked by ID", linked_by_id, "linked_by_id", hint="Series.isin(a_set)")

# %% [markdown]
# ### Why the system matters
#
# What if we ignore `source_system` and just ask "does this number appear in **any** ID column"?
# Run the cell below (no TODO). It links each row by number alone, then scores those links with the answer key.

# %%
if batch2 is not None:
    by_number = {}   # number -> registry record_id, from every system's column
    for system in SYSTEMS:
        for rid, sid in zip(registry.record_id, registry[f"{system}_id"]):
            if sid:
                by_number.setdefault(sid, rid)
    truth = dict(zip(key.record_id, key.true_registry_id))
    blind = {r.record_id: by_number[r.source_id] for r in batch2.itertuples() if r.source_id in by_number}
    blind_linked = len(blind)
    blind_wrong = sum(blind[rid] != truth[rid] for rid in blind)
    print(f"system-blind links: {blind_linked}, of which wrong: {blind_wrong}")
    display(key[key.record_id.isin([rid for rid in blind if blind[rid] != truth[rid]])])

# %% [markdown]
# Every wrong link is a **false merge**: two different people joined into one.
# Their damage tag is `id_collision`: the old system's ID happens to equal a *different* person's CRM ID.
# Same digits, different issuer, different person.
#
# **An ID number means nothing without the system that issued it.** That is why the key is `(source_system, source_id)`.
#
# Even done right, only a minority of rows link by ID. Many IDs are missing, and many were **regenerated**:
# same person, new number. Everything else must be matched on names and dates.

# %% [markdown]
# ## Step 3 · Normalize text
#
# `"José "`, `"jose"` and `"JOSE"` should compare equal. Write `clean(text)`:
#
# 1. Remove accents: `unicodedata.normalize("NFKD", text)`, then drop characters where `unicodedata.combining(c)` is true.
# 2. Lowercase.
# 3. Keep only `a-z`, `0-9` and spaces (`re.sub`).
# 4. Collapse repeated spaces into one, and strip the ends.
#
# An empty input returns `""`.

# %%
def clean(text: str) -> str:
    # BEGIN SOLUTION
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9 ]", "", text.lower())
    return re.sub(r"\s+", " ", text).strip()
    # END SOLUTION


EXAMPLES = ["  José O'Brien ", "ZOË", "Mary-Kate", ""]
clean_examples = [clean(s) for s in EXAMPLES]
clean_examples

# %%
check("clean() on the examples", lambda: [clean(s) for s in EXAMPLES], "clean_examples",
      hint="accents first, then lowercase, then keep [a-z0-9 ]")

# %% [markdown]
# ## Step 4 · Build the `exact` matcher
#
# For every batch-2 row, predict the registry `record_id` it belongs to, or `None` for "new person".
#
# 1. **ID pass:** if the row's `(source_system, source_id)` is in the registry crosswalk → that registry row.
# 2. Otherwise build a lookup key `(clean(first_name), clean(last_name), birth_date)`.
#    If the row has a birth date **and exactly one** registry row has the same key → that registry row.
# 3. Otherwise → `None` (new person).
#
# Return a dict `{batch-2 record_id: registry record_id or None}`.

# %%
def exact_match(registry: pd.DataFrame, batch: pd.DataFrame) -> dict:
    # BEGIN SOLUTION
    by_id = {(system, sid): rid for system in SYSTEMS
             for rid, sid in zip(registry.record_id, registry[f"{system}_id"]) if sid}
    by_key: dict = {}
    for r in registry.itertuples():
        by_key.setdefault((clean(r.first_name), clean(r.last_name), r.birth_date), []).append(r.record_id)
    pred = {}
    for r in batch.itertuples():
        if r.source_id and (r.source_system, r.source_id) in by_id:
            pred[r.record_id] = by_id[(r.source_system, r.source_id)]
            continue
        hits = by_key.get((clean(r.first_name), clean(r.last_name), r.birth_date), [])
        pred[r.record_id] = hits[0] if (r.birth_date and len(hits) == 1) else None
    return pred
    # END SOLUTION


pred = exact_match(registry, batch2) if registry is not None else None
n_predictions = len(pred) if pred else None
n_linked = sum(v is not None for v in pred.values()) if pred else None
n_predictions, n_linked

# %%
check("one prediction per batch-2 row", n_predictions, "n_predictions")
check("rows linked", n_linked, "n_linked", hint="ID pass first, then the unique name + birth date key")

# %% [markdown]
# ## Step 5 · Score it against the answer key
#
# For each batch-2 row compare your prediction with `true_registry_id` (empty string = really a new person):
#
# | Your prediction | Truth | Outcome |
# |---|---|---|
# | the right registry row | that row | **TP** (true link) |
# | some registry row | another row, or new | **FP** = **false merge** (dangerous!) |
# | `None` | a registry row exists | **FN** = **duplicate** |
# | `None` | new | **TN** |
#
# - `precision = TP / (TP + FP)`: of the links you made, how many were right?
# - `recall = TP / (rows whose truth is a registry row)`: of the real matches, how many did you find?
#
# Return a dict with keys `tp, fp, fn, tn, precision, recall, false_merges, duplicates`.

# %%
def evaluate(pred: dict, key: pd.DataFrame) -> dict:
    # BEGIN SOLUTION
    tp = fp = fn = tn = 0
    for r in key.itertuples():
        p, truth = pred.get(r.record_id), (r.true_registry_id or None)
        if p is not None:
            if p == truth:
                tp += 1
            else:
                fp += 1
        elif truth is not None:
            fn += 1
        else:
            tn += 1
    known = sum(1 for t in key.true_registry_id if t)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / known if known else 0.0,
            "false_merges": fp, "duplicates": fn}
    # END SOLUTION


scores = evaluate(pred, key) if pred else None
scores

# %%
for metric, tol in [("tp", 0), ("fp", 0), ("fn", 0), ("tn", 0), ("precision", 1e-9), ("recall", 1e-9)]:
    check(metric, lambda: (scores or {}).get(metric), f"scores.{metric}", tol=float(tol) if tol else 0,
          hint="re-read the outcome table above. If evaluate() looks right, re-check exact_match() in step 4")

# %% [markdown]
# ## Step 6 · Explore: what does `exact` miss?
#
# Every duplicate is a real person we failed to find. Which kinds of damage cause them?
# Run the cell (no check), then answer the questions below for yourself.

# %%
if pred:
    missed = key[[(not pred.get(r.record_id)) and bool(r.true_registry_id) for r in key.itertuples()]]
    tags = missed.damage.str.split().explode().value_counts()
    display(tags.head(10))

# %% [markdown]
# **Think about it**
#
# 1. Your matcher made zero false merges. Is that because the method is safe, or because of this data?
#    (Hint: could two different applicants share a name **and** a birth date in a large applicant pool?)
# 2. How many false merges would a system-blind ID pass (step 2) have added? Which damage tag caused them?
# 3. Which damage tags appear most among the duplicates? Which of them could a *similarity* score fix?
# 4. In one sentence: why is a false merge worse than a duplicate?
#
# **Next:** chapter 1 explains what a "model" is. Exercise 01 has you estimate your first model parameters.
