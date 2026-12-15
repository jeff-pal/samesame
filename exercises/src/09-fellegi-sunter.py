# TITLE: Fellegi-Sunter from scratch: learn m without labels (EM), weigh evidence in bits
# MINUTES: 50
# EXPECT: level_examples, u_dob, n_pairs_dob, n_pairs_name, em_step1, m_dob, w_dob, prior, nickname_bits, twin_bits, twin_prob, fs_check

# %% [markdown]
# # Exercise 09 · Fellegi-Sunter from scratch
#
# **Goal:** build a probabilistic matcher with numpy, and learn its parameters **without the answer key**.
#
# **You will practice:** numpy arrays, `np.bincount` with weights, and one famous algorithm: **EM** (Expectation-Maximization).
#
# **Where we are.** In exercise 01 you counted **m** (how often a field agrees for the *same* person) from the answer key.
# A real university has no answer key. In exercise 08 you guessed weights by hand. Now neither: the data itself will tell us.
#
# **The idea in one line:** if we knew which pairs were matches, we could count m. If we knew m, we could tell which
# pairs are matches. EM starts with a guess and alternates the two until they agree.
#
# **Analogy:** sorting a mixed pile of coins from two countries you have never seen. Guess "the heavy ones are country A".
# Look at what the heavy ones have in common (size, color). Re-sort using those traits. Repeat. The piles settle.
#
# Checks: ✅ correct · ❌ wrong · ⏳ not done yet. The full solution is in `solutions/09-fellegi-sunter.ipynb`.

# %%
# INCLUDE: _setup.py

# %%
# INCLUDE: _pipeline.py

# %% [markdown]
# ## Step 1 · Five comparisons, each with a few levels
#
# Fellegi-Sunter doesn't use raw similarities. Each comparison lands in a **level**:
#
# | Comparison | Levels (index 0, 1, 2) | From the feature |
# |---|---|---|
# | `first_name` | different · close · exact | `first_sim`: 1.0 → exact, `>= 0.80` → close, else different |
# | `last_name` | different · close · exact | `last_sim`, same rule |
# | `birth_date` | diff · swapped · exact | `dob`: `same_year` and `different` both → diff |
# | `email` | different · equal | `email` |
# | `phone` | different · equal | `phone` |
#
# A missing value (a `None` similarity, or `"missing"`) has **no level**: return `None`. It will count as 0 bits.
#
# **TODO:** write `levels(f)`. It takes a feature dict and returns a list of 5 level indexes (or `None`), in the order of `COMPS`.

# %%
LEVELS = {"first_name": ["different", "close", "exact"], "last_name": ["different", "close", "exact"],
          "birth_date": ["diff", "swapped", "exact"], "email": ["different", "equal"], "phone": ["different", "equal"]}
COMPS = list(LEVELS)


def levels(f: dict) -> list:
    # BEGIN SOLUTION
    def name(sim):
        if sim is None:
            return None
        return 2 if sim == 1.0 else (1 if sim >= 0.80 else 0)

    eq = {"different": 0, "equal": 1}
    return [name(f["first_sim"]), name(f["last_sim"]),
            {"different": 0, "same_year": 0, "swapped": 1, "exact": 2}.get(f["dob"]),
            eq.get(f["email"]), eq.get(f["phone"])]
    # END SOLUTION


PAIRS = {"twin": ("b2-0010", "r-0519"), "nickname": ("b2-0057", "r-0548"), "bait": ("b2-0001", "r-0302")}
level_examples = {n: levels(compare(B_BY_ID[b], R_BY_ID[r])) for n, (b, r) in PAIRS.items()}
if not all(level_examples.values()):
    level_examples = None
level_examples

# %%
check("levels of the three pairs", level_examples, "level_examples",
      hint="order: first_name, last_name, birth_date, email, phone. None only when the feature is missing")

# %% [markdown]
# Numpy wants numbers, not `None`. The helper below turns many pairs into one integer **matrix**:
# one row per pair, one column per comparison, and **-1 for missing**.

# %%
def matrix(pairs: list) -> np.ndarray:
    """pairs: [(batch row, registry row), ...] -> int array, shape (pairs, 5), -1 = missing."""
    rows = [[-1 if v is None else v for v in (levels(compare(b, r)) or [None] * 5)] for b, r in pairs]
    return np.array(rows, dtype=int).reshape(-1, len(COMPS))


# %% [markdown]
# ## Step 2 · u from random pairs
#
# **u(level)** = how often a level shows up when the two records are **different** people.
# Pick random pairs: almost every one is two strangers. So their level shares estimate u. No labels needed.
#
# Same recipe as exercise 01: 20,000 random pairs, `np.random.default_rng(0)`, batch indexes first, then registry.
#
# **TODO:** write `shares(col, n_levels, weights=None)`:
# 1. Keep only entries `>= 0` (drop missing).
# 2. Count each level with `np.bincount(..., weights=..., minlength=n_levels)`. With `weights`, each pair counts as its weight instead of 1.
# 3. Add **1** to every count (smoothing, as in exercise 01) and divide by the total.

# %%
def shares(col: np.ndarray, n_levels: int, weights=None):
    # BEGIN SOLUTION
    keep = col >= 0
    counts = np.bincount(col[keep], weights=None if weights is None else weights[keep], minlength=n_levels) + 1.0
    return counts / counts.sum()
    # END SOLUTION


rng = np.random.default_rng(0)
_bi, _ri = rng.integers(0, len(B), size=20_000), rng.integers(0, len(R), size=20_000)
X_random = matrix([(B[i], R[j]) for i, j in zip(_bi, _ri)])
u = {c: shares(X_random[:, j], len(LEVELS[c])) for j, c in enumerate(COMPS)}
u_dob = dict(zip(LEVELS["birth_date"], u["birth_date"].tolist())) if u["birth_date"] is not None else None
u_dob

# %%
check("u for birth date", u_dob, "u_dob", tol=1e-9, hint="drop -1, bincount, +1, divide. Same numbers as exercise 01")

# %% [markdown]
# ## Step 3 · Which pairs does EM learn from?
#
# EM learns m from **blocked pairs**: pairs that share something, so a good share of them are matches.
# EM splits pairs into two groups ("match" and "non-match") that explain the levels best.
#
# **The catch.** The u for non-matches came from random pairs. But blocked non-matches are not random:
# blocking picked them **because** they agree on something. Two strangers in a name block agree on the name far
# more often than u says. EM then decides they must be matches. (Step 7 lets you watch this go wrong.)
#
# **The fix** (it is what Splink does): train on a blocking rule, and learn **only the comparisons the rule did not use**.
# Inside a "same birth date" block, a stranger's name still agrees by chance, so u holds for the name.
#
# | Pass | Pairs | Learns |
# |---|---|---|
# | 1 | batch row and registry row with the **same birth date** | first_name, last_name, email, phone |
# | 2 | same **first and last name** (cleaned) | birth_date, email, phone |
#
# Only rows the ID pass didn't link take part. Run the cell.

# %%
REST = [b for b in B if b["record_id"] not in ID_LINK]


def block_on(rule) -> list:
    """All (batch row, registry row) pairs with the same non-empty rule(row)."""
    groups: dict = {}
    for r in R:
        if k := rule(r):
            groups.setdefault(k, []).append(r)
    return [(b, r) for b in REST if (k := rule(b)) for r in groups.get(k, [])]


X1 = matrix(block_on(lambda row: row["birth_date"]))
X2 = matrix(block_on(lambda row: (clean(row["first_name"]), clean(row["last_name"]))))
n_pairs_dob, n_pairs_name = len(X1), len(X2)
print("pass 1 pairs:", n_pairs_dob, "| pass 2 pairs:", n_pairs_name)

# %%
check("pairs with the same birth date", n_pairs_dob, "n_pairs_dob")
check("pairs with the same name", n_pairs_name, "n_pairs_name")

# %% [markdown]
# ## Step 4 · One EM iteration, by hand
#
# **E-step (Expectation).** With the current m, give each pair a match probability:
#
# ```
# total bits = log2(prior / (1 - prior)) + sum over comparisons of log2(m[level] / u[level])   (missing: 0)
# p          = 1 / (1 + 2 ** -total bits)
# ```
#
# **M-step (Maximization).** Re-count m as **probability-weighted** level shares: a pair with p = 0.9 counts as 0.9 of a match.
# That is `shares(column, n_levels, weights=p)`. The new prior is the average p.
#
# Start from a deliberately rough guess: prior 0.5, and "higher levels are more likely for a match".
# The helper `bits_table` gives, for every pair, the bits of each learned comparison.
#
# **TODO:** write `e_step(X, m, prior, learn)` (returns the array p) and `m_step(X, p, learn)` (returns `(new m dict, new prior)`).
# `learn` is the list of comparisons this pass learns.

# %%
def start_m(learn: list) -> dict:
    return {c: np.array([0.2, 0.8]) if len(LEVELS[c]) == 2 else np.array([0.1, 0.2, 0.7]) for c in learn}


def bits_table(X: np.ndarray, m: dict, learn: list) -> np.ndarray:
    """shape (pairs, len(learn)): log2(m/u) of each pair's level, 0 where the level is missing."""
    cols = []
    for c in learn:
        col, w = X[:, COMPS.index(c)], np.log2(m[c] / u[c])
        cols.append(np.where(col >= 0, w[np.clip(col, 0, None)], 0.0))
    return np.column_stack(cols)


def e_step(X: np.ndarray, m: dict, prior: float, learn: list):
    # BEGIN SOLUTION
    total = np.log2(prior / (1 - prior)) + bits_table(X, m, learn).sum(axis=1)
    return 1.0 / (1.0 + 2.0 ** -total)
    # END SOLUTION


def m_step(X: np.ndarray, p: np.ndarray, learn: list):
    # BEGIN SOLUTION
    new_m = {c: shares(X[:, COMPS.index(c)], len(LEVELS[c]), weights=p) for c in learn}
    return new_m, float(p.mean())
    # END SOLUTION


LEARN_1 = ["first_name", "last_name", "email", "phone"]
m0, prior0 = start_m(LEARN_1), 0.5
p1 = e_step(X1, m0, prior0, LEARN_1)
em_step1 = None
if p1 is not None:
    show = pd.DataFrame(X1[:5], columns=COMPS)
    show[[f"bits {c}" for c in LEARN_1]] = bits_table(X1[:5], m0, LEARN_1).round(2)
    show["p (E-step)"] = p1[:5].round(4)
    display(show)
    if (step := m_step(X1, p1, LEARN_1)) is not None:
        m1, prior1 = step
        print("first_name m before:", m0["first_name"].round(4), "after:", m1["first_name"].round(4))
        print("prior before:", prior0, "after:", round(prior1, 4))
        em_step1 = {"prior": round(prior1, 4), "first_name": m1["first_name"].round(4).tolist()}

# %%
check("one EM iteration on pass 1", em_step1, "em_step1", tol=1e-4,
      hint="E: prior bits + row sum of bits_table, then 1/(1+2**-total). M: shares(..., weights=p) and p.mean()")

# %% [markdown]
# **Read the table.** Column `-1` means missing. A pair agreeing on everything gets a large p; a pair agreeing on
# nothing but the birth date gets a small one. The M-step then counts levels, weighted by those p values.
# Look at `first_name`: "close" fell from 0.2 to about 0.085 and "exact" rose from 0.7 to about 0.83. The pairs that
# looked like matches mostly have an exact first name, so the M-step moves weight there.
#
# ## Step 5 · Loop until it settles, then combine the passes
#
# The loop below repeats E and M until the prior stops moving (change below 1e-6). Run it.
# Email and phone are learned in both passes: compare the two estimates. Close numbers from two different
# sets of pairs are a good sign. We keep pass 1's.

# %%
def em(X: np.ndarray, learn: list, max_iter: int = 500):
    m, prior = start_m(learn), 0.5
    for it in range(1, max_iter + 1):
        p = e_step(X, m, prior, learn)
        if p is None:
            return None
        m, new_prior = m_step(X, p, learn)
        if abs(new_prior - prior) < 1e-6:
            return m, new_prior, it
        prior = new_prior
    return m, prior, max_iter


fit1 = em(X1, LEARN_1)
fit2 = em(X2, ["birth_date", "email", "phone"])
m_dob = w_dob = None
if fit1 and fit2:
    print(f"pass 1: {fit1[2]} iterations, share of matches {fit1[1]:.3f}")
    print(f"pass 2: {fit2[2]} iterations, share of matches {fit2[1]:.3f}")
    print("email m, pass 1 vs 2:", fit1[0]["email"].round(3), fit2[0]["email"].round(3))
    print("phone m, pass 1 vs 2:", fit1[0]["phone"].round(3), fit2[0]["phone"].round(3))
    m = {**fit1[0], "birth_date": fit2[0]["birth_date"]}
    m_dob = dict(zip(LEVELS["birth_date"], m["birth_date"].tolist()))
    # BEGIN SOLUTION
    # STARTER: w_dob = None   # TODO: {level: log2(m / u)} for birth_date
    w_dob = {lv: math.log2(m_dob[lv] / u_dob[lv]) for lv in LEVELS["birth_date"]}
    # END SOLUTION

# %%
check("m for birth date (learned, no labels)", m_dob, "m_dob", tol=1e-6)
check("birth date weights in bits", w_dob, "w_dob", tol=1e-6, hint="math.log2(m_dob[level] / u_dob[level])")

# %% [markdown]
# Now every comparison, every level: m, u and the weight in bits. Run the cell.

# %%
if w_dob:
    display(pd.DataFrame([{"comparison": c, "level": lv, "m": round(m[c][k], 4), "u": round(u[c][k], 4),
                           "bits": round(math.log2(m[c][k] / u[c][k]), 2)}
                          for c in COMPS for k, lv in enumerate(LEVELS[c])]))

# %% [markdown]
# **Compare.** In exercise 01 you counted m for an exact birth date **with** the answer key. EM found a value close
# to it **without** one. The course app's `fs` matcher (`ss fs-params`) learns m = 0.9417, u = 0.0022, +8.73 bits.
# Yours differs a little, for honest reasons: other random pairs for u, two passes instead of three, five comparisons
# instead of nine (no ZIP, program, level or entry term). Same method, simpler model.

# %% [markdown]
# ## Step 6 · From bits to a probability
#
# To score a pair we need one more number: the **prior**, the share of candidate pairs that are matches before
# looking at any field. Each batch row has at most one true registry row among its candidates. So at most
# (rows to score) / (candidate pairs) of the pairs are matches. We use that bound as the prior. It is a little generous, on purpose: simple and explainable.
#
# ```
# total bits  = log2(prior / (1 - prior)) + sum of the pair's level weights
# probability = 2 ** bits / (1 + 2 ** bits)
# ```
#
# **TODO:** write `pair_bits(b, r)` (total bits for one pair, missing levels count 0) and `probability(bits)`.

# %%
n_cand_pairs = sum(len(CANDS[b["record_id"]]) for b in REST)
prior = round(len(REST) / n_cand_pairs, 6)
print(f"prior = {len(REST)} rows / {n_cand_pairs} candidate pairs = {prior}")


def pair_bits(b: dict, r: dict):
    # BEGIN SOLUTION
    total = math.log2(prior / (1 - prior))
    for c, lv in zip(COMPS, levels(compare(b, r))):
        if lv is not None:
            total += math.log2(m[c][lv] / u[c][lv])
    return total
    # END SOLUTION


def probability(bits: float):
    # BEGIN SOLUTION
    return 2 ** bits / (1 + 2 ** bits)
    # END SOLUTION


nickname_bits = twin_bits = twin_prob = None
if m_dob and pair_bits(B_BY_ID["b2-0057"], R_BY_ID["r-0548"]) is not None:
    nickname_bits = round(pair_bits(B_BY_ID["b2-0057"], R_BY_ID["r-0548"]), 4)
    twin_bits = round(pair_bits(B_BY_ID["b2-0010"], R_BY_ID["r-0519"]), 4)
    twin_prob = probability(twin_bits)
    twin_prob = None if twin_prob is None else round(twin_prob, 6)
    for label, (b, r) in {"Benjamin Wilson vs himself (r-0518)": ("b2-0010", "r-0518"),
                          "Benjamin Wilson vs his twin (r-0519)": ("b2-0010", "r-0519"),
                          "Beth Moore vs Elizabeth Moore (nickname)": ("b2-0057", "r-0548")}.items():
        bits = pair_bits(B_BY_ID[b], R_BY_ID[r])
        print(f"{label:<42} {bits:+7.2f} bits   p = {probability(bits):.6f}")

# %%
check("nickname pair: total bits", nickname_bits, "nickname_bits", tol=1e-3,
      hint="start from the prior in bits; add log2(m/u) for each non-missing level")
check("twin pair (Benjamin vs Stephen): total bits", twin_bits, "twin_bits", tol=1e-3)
check("twin pair: probability", twin_prob, "twin_prob", tol=1e-6, hint="2**bits / (1 + 2**bits)")

# %% [markdown]
# **Look at the twins.** Both of Benjamin's candidates get a probability that rounds to 1.0. In bits they are
# about 9 apart: the first name. Probabilities saturate near 1; bits keep counting. Exercise 11 uses exactly that.

# %%
fs_check = ({"m_dob": [round(float(x), 6) for x in m["birth_date"]],
             "u_dob": [round(float(x), 6) for x in u["birth_date"]], "prior": prior} if m_dob else None)

# %% [markdown]
# ## Step 7 · Explore: what if we skip the passes?
#
# Run EM once on **all** candidate pairs from blocking, learning all five comparisons. No check. Watch the share of matches.

# %%
if m_dob:
    X_all = matrix([(B_BY_ID[b["record_id"]], R_BY_ID[r]) for b in REST for r in CANDS[b["record_id"]]])
    naive = em(X_all, COMPS)
    print(f"{len(X_all)} pairs, {naive[2]} iterations, share EM calls matches: {naive[1]:.4f}")
    print("birth date 'diff' weight:", round(math.log2(naive[0]["birth_date"][0] / u["birth_date"][0]), 2), "bits")

# %% [markdown]
# EM calls almost **every** candidate pair a match, and a different birth date stops counting against a pair.
# The blocked strangers agree on names far more than random-pair u expects, and the "match" group swallows them.
# EM is not wrong: it found the best two-group split of *these* pairs. The pairs were the problem. That is why step 3 picks them with care.
#
# **Think:** why does EM need no labels? (Hint: what did it use instead to tell the two groups apart? Think about u,
# and about fields that agree *together* far more often than chance would allow.)
#
# **Next:** exercise 11 takes these probabilities and bits and sets the thresholds, including the runner-up margin.
