# TITLE: Ghost applicants: find the ring with union-find
# MINUTES: 40
# EXPECT: ring_actions, max_pair_name_sim, phone_demo, n_shared_phones, biggest_phone, uf_demo, path_after, n_components, top_sizes, people_hist, flagged, metrics, sweep

# %% [markdown]
# # Exercise G · Ghost applicants: when the entity is the actor
#
# **Goal:** find the ring of fake applicants in batch 5 yourself, with a graph and union-find.
#
# **You will practice:** dictionaries of lists, a small class, connected components, and precision/recall.
#
# **Where we are.** Batch 5 comes from the `events` system (college fairs, info sessions): no birth dates,
# nicknames, phone numbers. Every matcher in this course decides each row on its own: "is this row someone in
# the registry?" For a ring of invented applicants the honest answer is "no, a new person", twelve times. Each
# answer is right. The total is wrong: twelve people who don't exist would be counted in the ACTS report.
#
# **The idea in one line:** stop asking "are these two rows the same person?" and ask "which rows hang together
# through shared contact details, and how many people is that?"
#
# **Analogy:** twelve letters with twelve different names, all with the same return address. No single letter
# looks wrong. The pile does.
#
# This is the real stage in `src/samesame/rings.py` (and `GET /api/learn/rings`), rewritten in plain pandas.
# Where the notebook simplifies, it says so. The flagged rows at the end must equal what the app flags.
#
# Checks: ✅ correct · ❌ wrong · ⏳ not done yet. The full solution is in `solutions/G-ghost-ring.ipynb`.

# %%
# INCLUDE: _setup.py

# %%
from collections import Counter, defaultdict
from itertools import combinations

from rapidfuzz import fuzz

# %% [markdown]
# ## Step 1 · What pairwise matching says
#
# Ring detection runs **after** matching, so it can use the matcher's answer. This notebook doesn't re-run
# Fellegi-Sunter (exercise 09 builds one), so `batch5_fs_decisions.csv` holds its decisions for batch 5: the
# pipeline's answer from chapter 9 (`fs`, default thresholds). One row per batch row: `link` (with the registry `master_id`), `new` or
# `review`. Run the cell.

# %%
registry, batch5 = load("registry.csv"), load("batch5.csv")
decisions = load("batch5_fs_decisions.csv")
key5 = load("answer_key_batch5.csv")
print(len(registry), "registry rows;", len(batch5), "rows in batch 5 from", batch5.source_system.unique().tolist())
print("fs decided:", decisions.action.value_counts().to_dict())
B_BY_ID = {b["record_id"]: b for b in batch5.to_dict("records")}

# %% [markdown]
# 🔑 Now peek at the answer key to see the problem. `answer_key_batch5.csv` has the batch-2 key's
# columns plus `ring_id`: empty for real people, `ring-1` for the planted ring. The matcher never sees it.
#
# **TODO:** count how `fs` decided the ring rows: a dict like `{"link": 3, "new": 9}`.

# %%
ring_ids = sorted(key5.loc[key5.ring_id != "", "record_id"])
print(len(ring_ids), "ring rows:", ring_ids)
# BEGIN SOLUTION
ring_actions = decisions[decisions.record_id.isin(ring_ids)].action.value_counts().to_dict()
# STARTER: ring_actions = None   # TODO: filter decisions to ring_ids, then value_counts().to_dict()
# END SOLUTION
ring_actions

# %%
check("how fs decided the ring rows", ring_actions, "ring_actions", hint="decisions.record_id.isin(ring_ids)")

# %% [markdown]
# Every one of them is "new". Was the matcher fooled? Compare the ring rows **with each other**, pair by pair, the
# way a matcher would. No birth dates here, so names carry the comparison.
#
# **TODO:** write `name_sim(a, b)`: `fuzz.token_sort_ratio` (0 to 100) of the two lowercased full names
# (`"first last"`). The cell takes the highest score over all 66 pairs.

# %%
def name_sim(a: dict, b: dict) -> float:
    # BEGIN SOLUTION
    return fuzz.token_sort_ratio(f"{a['first_name']} {a['last_name']}".lower(),
                                 f"{b['first_name']} {b['last_name']}".lower())
    # END SOLUTION


ring_rows = [B_BY_ID[r] for r in ring_ids]
pairs = [(name_sim(a, b), a, b) for a, b in combinations(ring_rows, 2)]
max_pair_name_sim = None
if pairs and pairs[0][0] is not None:
    s, a, b = max(pairs, key=lambda p: p[0])
    max_pair_name_sim = round(s, 1)
    print(len(pairs), "pairs; the most alike:", a["first_name"], a["last_name"], "vs", b["first_name"],
          b["last_name"], "→", max_pair_name_sim)
    print("phones:", sorted({r["phone"] for r in ring_rows}), " ZIPs:", sorted({r["postal_code"] for r in ring_rows}))

# %%
check("the most alike pair of ring names", max_pair_name_sim, "max_pair_name_sim", tol=0.05)

# %% [markdown]
# Pairwise thinking says **all different people**, and it is right. No pair is the same person. The matcher did
# its job. The signal is not in any pair: twelve names, **one phone**, one ZIP. You need to look at groups.
#
# From here on, forget the answer key until Step 8. You will find the ring without it.

# %% [markdown]
# ## Step 2 · Normalize phones
#
# The same phone arrives as `(646) 555-0166`, `646.555.0166` or `+1 646 555 0166`. Before comparing, keep the
# digits only, and the last 10 of them (that drops a leading US country code `1`). An empty phone stays `""`.
#
# **TODO:** write `norm_phone(p)`. Same rule as `norm_phone` in `src/samesame/normalize.py`.

# %%
def norm_phone(p: str) -> str:
    # BEGIN SOLUTION
    return re.sub(r"\D", "", p or "")[-10:]
    # END SOLUTION


phone_demo = [norm_phone(p) for p in ["(646) 555-0166", "+1 646.555.0166", ""]]
phone_demo

# %%
check("normalized phones", phone_demo, "phone_demo", hint=r"re.sub(r'\D', '', p), then [-10:]")

# %% [markdown]
# ## Step 3 · Keys, and who holds them
#
# The graph has one **node** per row: every registry row plus every batch-5 row. Two rows get an **edge** when they
# share a **contact key**: a pair like `("phone", "6465550166")`. Three kinds of key, each normalized:
#
# | Key | Normalized as |
# |---|---|
# | `phone` | digits only, last 10 |
# | `zip` | `postal_code`, trimmed |
# | `email` | lowercased, exact |
#
# One rule matters a lot: **an empty value is never a key.** Otherwise every row with no phone would join one giant
# group through `("phone", "")`.
#
# **TODO 1:** `contact_keys(row, keys)`: the list of `(kind, value)` pairs for the kinds in `keys`, skipping empties.
#
# **TODO 2:** `holders_of(keys)`: a dict from each key to the list of row ids that hold it, in `ROWS` order.

# %%
KEY_FUNCS = {
    "phone": lambda r: norm_phone(r["phone"]),
    "zip": lambda r: r["postal_code"].strip(),
    "email": lambda r: r["email"].strip().lower(),
}
ROWS = {r["record_id"]: r for r in registry.to_dict("records") + batch5.to_dict("records")}   # registry first
REGISTRY_IDS = set(registry.record_id)
BATCH_IDS = set(batch5.record_id)


def contact_keys(row: dict, keys: tuple) -> list:
    # BEGIN SOLUTION
    out = []
    for kind in keys:
        value = KEY_FUNCS[kind](row)
        if value:
            out.append((kind, value))
    return out
    # END SOLUTION


def holders_of(keys: tuple) -> dict:
    # BEGIN SOLUTION
    out = defaultdict(list)
    for rid, row in ROWS.items():
        for key in contact_keys(row, keys):
            out[key].append(rid)
    return dict(out)
    # END SOLUTION


H = holders_of(("phone",))
n_shared_phones = biggest_phone = None
if H:
    shared = {k: ids for k, ids in H.items() if len(ids) > 1}
    n_shared_phones = len(shared)
    top = max(shared, key=lambda k: len(shared[k]))
    biggest_phone = [top[1], len(shared[top])]
    print(len(H), "distinct phones;", n_shared_phones, "held by 2+ rows; the most held:", biggest_phone)

# %%
check("phones held by two or more rows", n_shared_phones, "n_shared_phones",
      hint="skip empty values; count keys whose list has 2+ ids")
check("the most-held phone and how many rows hold it", biggest_phone, "biggest_phone")

# %% [markdown]
# ## Step 4 · Union-find
#
# Edges alone are not groups. If A shares a phone with B, and B shares a ZIP with C, then A, B and C are one group
# even though A and C share nothing. Finding those groups is **connected components**, and the classic tool is
# **union-find** (also called disjoint sets).
#
# 1. Every element has a **parent**. At the start, each element is its own parent: a group of one.
# 2. `find(x)` follows parents up to the **root**, the element that is its own parent. The root names the group.
# 3. `union(a, b)` joins two groups: point `a`'s root at `b`'s root.
# 4. **Path compression:** after `find` walks a long chain, it points every element on the way straight at the
#    root. The next `find` is one step.
#
# **Analogy:** a company org chart. To learn who your CEO is, you ask your boss, who asks theirs. Path compression
# is writing the CEO's name on everyone's desk on the way back down.
#
# The textbook version also adds **union by rank** (hang the shorter tree under the taller one). It is left out on
# purpose, as in `rings.py`: path compression alone keeps the chains short for a few thousand rows, and the code
# stays readable.
#
# **TODO:** write `find` (with path compression) and `union`. `groups` is given. Mirrors `UnionFind` in `rings.py`.

# %%
class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        # BEGIN SOLUTION
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while x != root:   # path compression
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root
        # STARTER: self.parent.setdefault(x, x)
        # STARTER: return x   # TODO: walk up to the root, then point every element on the way at it
        # END SOLUTION

    def union(self, a, b):
        # BEGIN SOLUTION
        self.parent[self.find(a)] = self.find(b)
        # END SOLUTION

    def groups(self) -> dict:
        out = defaultdict(list)
        for x in self.parent:
            out[self.find(x)].append(x)
        return dict(out)


uf = UnionFind()
for a, b in [("a", "b"), ("b", "c"), ("d", "e")]:
    uf.union(a, b)
uf.find("f")
demo_groups = uf.groups().values()
uf_demo = sorted(sorted(g) for g in demo_groups) if any(len(g) > 1 for g in demo_groups) else None

chain = ["r1", "r2", "r3", "r4", "r5", "r6"]
uf2 = UnionFind()
for a, b in zip(chain, chain[1:]):
    uf2.union(a, b)        # r1 → r2 → r3 → r4 → r5 → r6: a chain six long
uf2.find("r1")             # one find from the bottom...
path_after = [uf2.parent[x] for x in chain] if len(uf2.parent) == len(chain) else None
print("groups:", uf_demo, "\nparents after find('r1'):", path_after)

# %%
check("groups from a-b, b-c, d-e and a lone f", uf_demo, "uf_demo", hint="union must join the ROOTS")
check("every parent after one find (path compression)", path_after, "path_after",
      hint="second loop: on the way up again, set parent[x] = root")

# %% [markdown]
# ## Step 5 · Components over phone
#
# Build the real graph. For each key, union every row holding it with the **first** row that holds it (that is
# enough: they all end up with one root). Make sure every row is in the structure, even rows with no phone.
#
# **TODO:** fill in `components(keys)`. It returns the groups of **2 or more** rows, each sorted.

# %%
def components(keys: tuple) -> list:
    uf = UnionFind()
    # BEGIN SOLUTION
    for rid in ROWS:
        uf.find(rid)
    for key, ids in holders_of(keys).items():
        for rid in ids[1:]:
            uf.union(rid, ids[0])
    # END SOLUTION
    return [sorted(g) for g in uf.groups().values() if len(g) >= 2]


comps = components(("phone",))
n_components = len(comps) or None
top_sizes = sorted(map(len, comps), reverse=True)[:5] or None
print(n_components, "groups of 2+ rows sharing a phone; the largest:", top_sizes)

# %%
check("groups of two or more rows", n_components, "n_components")
check("the five largest group sizes", top_sizes, "top_sizes")

# %% [markdown]
# ## Step 6 · People, not rows
#
# Most of those groups are innocent. A registry row and its own batch-5 duplicate share a phone: that is one person
# with two rows. A household (twins, a parent and a child) shares a phone too: two people. Counting rows would flag
# families. Count **people**.
#
# The rule reuses the matcher's answer instead of guessing from names:
#
# - the registry holds one row per person, so each registry row is one person;
# - a batch row that `fs` **linked** to a registry row inside the same group is already counted;
# - any other batch row (`new`, `review`, or linked to someone outside the group) is its own person.
#
# Honest limit, the same as in `rings.py`: a duplicate the matcher missed counts twice.
#
# **TODO:** write `count_people(members)`. `LINKS` maps each linked batch row to its registry `master_id`.

# %%
LINKS = {d["record_id"]: d["master_id"] for d in decisions.to_dict("records") if d["action"] == "link"}


def count_people(members: list) -> int:
    # BEGIN SOLUTION
    inside = set(members)
    return sum(1 for m in members if m in REGISTRY_IDS or LINKS.get(m) not in inside)
    # END SOLUTION


people = [count_people(c) for c in comps]
people_hist = dict(sorted(Counter(people).items())) if people and None not in people else None
print("groups by number of people:", people_hist)
four = next((c for c in comps if len(c) == 4), None)
if four and people_hist:
    print("\na 4-row group,", count_people(four), "people:")
    for m in four:
        r = ROWS[m]
        print(f"  {m:8} {r['first_name']:>10} {r['last_name']:<12} {r['phone']}  fs: "
              f"{LINKS.get(m, 'registry row' if m in REGISTRY_IDS else 'not linked')}")

# %%
check("how many groups hold 1, 2, ... people", people_hist, "people_hist",
      hint="a registry row always counts; a batch row counts unless LINKS points inside the group")

# %% [markdown]
# ## Step 7 · Flag
#
# A group is flagged when it holds at least `min_people` people **and** at least one batch row (a group of
# registry rows only is old news). The default is 5: a margin of two over the largest household measured here (3).
#
# Flagged rows go to **review**, with a reason like "shares phone (646) 555-0166 with 11 other applicants". The
# stage never rejects anyone: a large family or a shared dorm phone can be legitimate, and a false accusation is
# worse than a missed ring (precision over recall).
#
# **TODO:** `flag(comps, min_people)`: the sorted list of **batch** row ids in flagged groups.

# %%
def flag(comps: list, min_people: int = 5) -> list:
    # BEGIN SOLUTION
    out = []
    for c in comps:
        in_batch = [m for m in c if m in BATCH_IDS]
        if in_batch and count_people(c) >= min_people:
            out += in_batch
    return sorted(out)
    # END SOLUTION


flagged = flag(comps) or None
print(len(flagged or []), "rows flagged:", flagged)

# %%
check("the flagged batch rows (phone, min_people 5)", flagged, "flagged")

# %% [markdown]
# ## Step 8 · Measure
#
# 🔑 Back to the answer key. `RING` is the set of batch rows with a `ring_id`.
#
# - **precision** = flagged rows that are in the ring ÷ flagged rows (None if nothing is flagged);
# - **recall** = flagged rows that are in the ring ÷ ring rows (None if there is no ring).
#
# **TODO:** `measure(flagged)` returns `{"precision": ..., "recall": ...}`.

# %%
RING = set(key5.loc[key5.ring_id != "", "record_id"])


def measure(flagged) -> dict:
    # BEGIN SOLUTION
    f = set(flagged or [])
    hits = len(f & RING)
    return {"precision": hits / len(f) if f else None, "recall": hits / len(RING) if RING else None}
    # END SOLUTION


metrics = measure(flagged)
metrics

# %%
check("precision and recall against ring_id", metrics, "metrics", tol=1e-9)

# %% [markdown]
# ## Step 9 · Other keys, other bars
#
# Phone was a choice. Try ZIP and exact email, and all three together, at `min_people` 2 to 5. `ring_hits` is
# given: `[rows flagged, of which in the ring]`.
#
# **TODO:** build `sweep`: a dict from `",".join(keys)` (`"phone"`, `"zip"`, `"email"`, `"phone,zip,email"`) to a
# dict from `min_people` (2, 3, 4, 5) to `ring_hits(keys, min_people)`.

# %%
KEY_SETS = [("phone",), ("zip",), ("email",), ("phone", "zip", "email")]


def ring_hits(keys: tuple, min_people: int):
    f = flag(components(keys), min_people)
    return [len(f), len(set(f) & RING)] if f is not None else None


# BEGIN SOLUTION
sweep = {",".join(keys): {mp: ring_hits(keys, mp) for mp in (2, 3, 4, 5)} for keys in KEY_SETS}
# STARTER: sweep = None   # TODO: a dict comprehension over KEY_SETS, with one over (2, 3, 4, 5) inside
# END SOLUTION
if sweep:
    display(pd.DataFrame({k: {f"min_people {mp}": f"{v[0]} flagged, {v[1]} ring" for mp, v in row.items()}
                          for k, row in sweep.items()}))

# %%
check("flags and ring hits per key set and bar", sweep, "sweep")

# %% [markdown]
# **Read the table, column by column.**
#
# - **phone:** at 5, 4 and 3, exactly the twelve ring rows. At 2, 34 more rows: two-person groups, the kind a
#   household makes (twins, a parent and a child on one home phone).
# - **zip:** ZIP finds the ring too. But at 3 a false group appears, and at 2 many more.
# - **email:** nothing at 5, 4 or 3. At 2 it flags 12 rows, none of them in the ring.
# - **all three:** a union of edges. It flags the ring, but it inherits ZIP's false groups at low bars.
#
# More keys means more edges, so usually bigger groups: here recall went up or stayed, and precision went down or
# stayed. It is not guaranteed: an added edge can pull a batch row's linked registry row into its group, and then
# that batch row stops counting as a separate person, so the people count can drop. `min_people` is the knob that
# buys the precision back.
#
# **Where this notebook simplifies `rings.py`:** it reads `fs`'s decisions from a CSV instead of running the
# matcher; it returns only the flagged ids, not the per-group reason text or the shared-keys list. The groups,
# the people count and the flags are the same, and a test checks the flags against `GET /api/learn/rings`.

# %% [markdown]
# ## Think
#
# The ring's operator reads this course. Next season, **each ghost gets its own phone number**, and the phone
# graph falls apart into twelve groups of one.
#
# 1. What would you link on next, and why?
# 2. What would that cost in false flags? Use the sweep table to reason about it, then say what changes with real
#    data instead of synthetic data.
#
# Write your answer down before you read chapter G's Check.
