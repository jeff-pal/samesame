# TITLE: Thresholds and the runner-up margin: where to draw the lines
# MINUTES: 35
# EXPECT: fs_check, n_by_band, counts, scores, sweep, twin_gap, twin_decisions, margin_sweep

# %% [markdown]
# # Exercise 11 · Thresholds and the runner-up margin
#
# **Goal:** turn match probabilities into decisions, and see what each line you draw costs.
#
# **You will practice:** small decision functions, sweeping a parameter, and reading a trade-off table.
#
# **The idea in one line:** a model gives a number. A **policy** turns it into an action. Three knobs make the policy:
#
# | Knob | Default | Meaning |
# |---|---|---|
# | upper | 0.995 | link only at or above this probability |
# | lower | 0.20 | below this, call it a new applicant |
# | margin | 5 bits | and the best candidate must lead the runner-up by this many bits (2^5 = 32 times more likely) |
#
# Everything between the bars goes to **review**: a person decides.
#
# **Analogy:** a smoke alarm. Set it too sensitive and you wave a towel at it every time you cook (reviews).
# Set it too lax and it stays quiet during a fire (false merges). The sensor is the model; the setting is yours.
#
# The 0.995 is not derived from anything. It is a **chosen precision margin**: a false merge (two people joined)
# costs more than a duplicate, so the bar sits high on purpose.
#
# Checks: ✅ correct · ❌ wrong · ⏳ not done yet. The full solution is in `solutions/11-thresholds.ipynb`.

# %%
# INCLUDE: _setup.py

# %%
# INCLUDE: _pipeline.py

# %%
# INCLUDE: _fs.py

# %% [markdown]
# ## Step 1 · What the model hands you
#
# The cells above rebuilt the pipeline and the Fellegi-Sunter model from exercise 09.
# `RANKED[row id]` lists each candidate as `(registry id, probability, bits)`, best first.
# Here is Benjamin Wilson, the twin from exercises 06 and 09. Run it.

# %%
display(pd.DataFrame(RANKED["b2-0010"][:3], columns=["registry id", "probability", "bits"]))

# %% [markdown]
# Now look at the whole batch: where does each row's **best** probability fall? Run the cell.
# Most rows sit at the two ends. The rows in the middle are the hard ones, and the bars decide what happens to them.

# %%
BANDS = [(0.0, 0.2), (0.2, 0.5), (0.5, 0.9), (0.9, 0.995), (0.995, 1.01)]
best = [RANKED[rid][0][1] if RANKED[rid] else 0.0 for rid in RANKED]
n_by_band = {f"{lo:g} to {min(hi, 1):g}": sum(lo <= p < hi for p in best) for lo, hi in BANDS}
for band, n in n_by_band.items():
    print(f"{band:<14} {n:4d} {'█' * (n // 10)}")

# %%
check("rows per probability band", n_by_band, "n_by_band")

# %% [markdown]
# ## Step 2 · The decision rule
#
# For one batch row:
#
# 1. **ID pass:** in `ID_LINK` → `("link", that registry id)`.
# 2. No candidates, or best probability `< lower` → `("new", None)`.
# 3. Best probability `>= upper` **and** `gap >= margin` → `("link", best registry id)`.
#    `gap` = best bits minus the runner-up's bits. With only one candidate, the gap is infinite.
# 4. Anything else → `("review", None)`.
#
# Why bits for the gap? Probabilities pile up near 1.0: 0.99998 and 1.0 look the same. Bits keep counting.
#
# **TODO:** write `decide(rid, upper, lower, margin)`.

# %%
UPPER, LOWER, MARGIN = 0.995, 0.20, 5.0


def decide(rid: str, upper: float = UPPER, lower: float = LOWER, margin: float = MARGIN):
    # BEGIN SOLUTION
    if rid in ID_LINK:
        return ("link", ID_LINK[rid])
    ranked = RANKED.get(rid, [])
    if not ranked or ranked[0][1] < lower:
        return ("new", None)
    gap = ranked[0][2] - ranked[1][2] if len(ranked) > 1 else float("inf")
    if ranked[0][1] >= upper and gap >= margin:
        return ("link", ranked[0][0])
    return ("review", None)
    # END SOLUTION


def decide_all(upper=UPPER, lower=LOWER, margin=MARGIN) -> dict:
    return {b["record_id"]: decide(b["record_id"], upper, lower, margin) for b in B}


decisions = decide_all()
counts = (pd.Series([a for a, _ in decisions.values()]).value_counts().to_dict()
          if all(d is not None for d in decisions.values()) else None)
counts

# %%
check("link / review / new at the defaults", counts, "counts", hint="ID pass first; the gap is in bits (index 2)")

# %% [markdown]
# ## Step 3 · Score it
#
# `evaluate` is exercise 08's, given here. Run the cell.

# %%
def evaluate(decisions: dict) -> dict:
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


scores = evaluate(decisions) if counts else None
scores

# %%
check("scores at 0.995 / 0.20 / 5 bits", scores, "scores", tol=1e-4)

# %% [markdown]
# **Compare with the course app.** Its `fs` matcher, at the same three settings, gets 0 false merges, recall 0.938,
# 1 duplicate and 36 reviews. Yours: no false merges either, lower recall, 16 duplicates instead of 1, and more
# reviews. The app's model has nine
# comparisons instead of five (ZIP, program, level, entry term), and two hard rules on top (no link across a
# generation; no link on name, program and term alone).

# %% [markdown]
# ## Step 4 · Sweep the upper bar
#
# Move one knob, keep the others. Each row of the table is one policy.
#
# **TODO:** write `sweep_upper(uppers)`: for each upper bar, decide the batch (lower 0.20, margin 5) and evaluate.
# Return a list of dicts: `{"upper": u, **evaluate(...)}`.

# %%
UPPERS = [0.5, 0.9, 0.99, 0.995, 0.999, 0.9999]


def sweep_upper(uppers: list) -> list:
    # BEGIN SOLUTION
    return [{"upper": up, **evaluate(decide_all(up, LOWER, MARGIN))} for up in uppers]
    # END SOLUTION


sweep = sweep_upper(UPPERS) if counts else None
if sweep:
    display(pd.DataFrame(sweep).drop(columns="tp"))
    print("\nrecall (█) and reviews (░) as the upper bar rises")
    for row in sweep:
        print(f"{row['upper']:<7} {'█' * round(row['recall'] * 40):<40} {row['recall']:.3f}   "
              f"{'░' * (row['reviews'] // 2)} {row['reviews']}")

# %%
check("the sweep table", sweep, "sweep", tol=1e-4, hint="one dict per upper bar, lower and margin fixed")

# %% [markdown]
# **Read it.** Low bars buy recall and cut reviews, and false merges creep in. High bars buy safety and cost
# reviewer time. There is no free row: every bar trades one error for another. Here 0.995 and 0.999 give the
# same result, because no best candidate lands between them.
#
# The lower bar trades the other way: it moves rows between **new** and **review**. Run the next cell and watch
# duplicates turn into reviews as the bar drops.

# %%
if sweep:
    display(pd.DataFrame([{"lower": lo, **evaluate(decide_all(UPPER, lo, MARGIN))} for lo in [0.01, 0.05, 0.2, 0.5, 0.9]])
            .drop(columns="tp"))

# %% [markdown]
# ## Step 5 · The twins, decided by the margin
#
# Back to Benjamin Wilson (`b2-0010`). His own registry row and his twin Stephen's **both** clear 0.995.
# The **ranking** already puts Benjamin's own row first: it has more bits. The margin asks a different question:
# is that lead big enough to link **without a person looking**? Or is the runner-up close enough to need a review?
#
# **TODO:** set `twin_gap`: the bits of Benjamin's best candidate minus the runner-up's, rounded to 2 decimals.

# %%
if counts:
    for rid, p, bits in RANKED["b2-0010"][:2]:
        print(f"{rid}  {R_BY_ID[rid]['first_name']:<10} p = {p:.6f}   {bits:+.2f} bits")
# BEGIN SOLUTION
# STARTER: twin_gap = None   # TODO: RANKED["b2-0010"][0][2] - RANKED["b2-0010"][1][2], rounded
twin_gap = round(RANKED["b2-0010"][0][2] - RANKED["b2-0010"][1][2], 2)
# END SOLUTION
twin_decisions = ({f"margin {mg:g}": decide("b2-0010", margin=mg) for mg in (0, 5, 12)}
                  if counts and twin_gap is not None else None)
twin_gap, twin_decisions

# %%
check("bits between Benjamin and his twin", twin_gap, "twin_gap", tol=0.01)
check("Benjamin's decision at margins 0, 5 and 12 bits", twin_decisions, "twin_decisions")

# %% [markdown]
# In probability the twins are 1.000000 and 0.999984: no visible difference. In bits they are about 9 apart,
# all of it from the first name. 9 bits means Benjamin's own row is about 2^9 ≈ 500 times more likely than his twin's.
# That clears the 5-bit margin, so the row links with no review. Ask for 12 bits and the same row goes to review.
# The ranking chose the candidate; the margin decided whether a person must confirm it.
#
# The course app's richer model gives the same two candidates +37.0 and +26.2 bits (`ss explain b2-0010`): a gap of
# 10.8. Same story, bigger numbers. That is why 12 bits, not 10, is the margin that sends the row to review in both.
#
# Where does a margin **stop** a wrong link? Lower the upper bar to 0.9 and count false merges with and without
# a margin. Run the cell.

# %%
if counts:
    margin_sweep = [{"margin": mg, **evaluate(decide_all(0.9, LOWER, mg))} for mg in (0, 1, 2, 3, 5, 8)]
    display(pd.DataFrame(margin_sweep).drop(columns="tp"))
    for rid in ["b2-0041", "b2-0103"]:
        b = B_BY_ID[rid]
        top = [(r, R_BY_ID[r]["birth_date"], round(bits, 2)) for r, _, bits in RANKED[rid][:2]]
        print(f"{rid} {b['first_name']} {b['last_name']} (no birth date): top two {top}")
else:
    margin_sweep = None

# %%
check("margin sweep at upper 0.9", margin_sweep, "margin_sweep", tol=1e-4)

# %% [markdown]
# Without a birth date, two registry people with the same name score **exactly** the same bits. Gap 0.
# With no margin, the matcher takes whichever comes first in the list. For `b2-0041` that is the wrong Elizabeth
# Harris (the answer key says `r-0468`). `b2-0103` is a new applicant, so either Min Li is a false merge.
# A margin of even 1 bit sends both rows to review. At the default 0.995 bar these rows were in review anyway
# (p = 0.98): the margin is the second lock on the same door.
#
# One false merge survives every margin: `b2-0111`, Rebecca Harris, a **new** applicant. Only one registry row
# scores well for her (+5.06 bits, p = 0.97); the runner-up sits near −11 bits, 16 bits behind. A margin only
# protects against a **close second**. With a single strong candidate (or only one candidate: an infinite gap)
# it cannot help. Only the upper bar, and a person in review, can stop that link. At 0.995 it does.
#
# **Think:** for a future pair of twins, which knob would you trust more to prevent a false merge: a higher upper bar
# or a bigger margin? Why? (Hint: look again at Benjamin's two probabilities.)
