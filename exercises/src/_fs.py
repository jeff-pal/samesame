# The Fellegi-Sunter model from exercise 09, compact. Run this cell. You don't need to edit it.
# Same comparisons, same u (random pairs), same two EM passes, same prior. It defines:
#   RANKED     batch id -> [(registry id, probability, bits), ...], best first (rows the ID pass didn't link)
#   pair_bits  (b, r) -> total bits for one pair         fs_check   m, u (birth date) and prior, to compare with 09
LEVELS = {"first_name": 3, "last_name": 3, "birth_date": 3, "email": 2, "phone": 2}
COMPS = list(LEVELS)


def levels(f: dict) -> list:
    def name(sim):
        return None if sim is None else (2 if sim == 1.0 else (1 if sim >= 0.80 else 0))
    eq = {"different": 0, "equal": 1}
    return [name(f["first_sim"]), name(f["last_sim"]),
            {"different": 0, "same_year": 0, "swapped": 1, "exact": 2}.get(f["dob"]), eq.get(f["email"]), eq.get(f["phone"])]


def matrix(pairs: list) -> np.ndarray:
    return np.array([[-1 if v is None else v for v in levels(compare(b, r))] for b, r in pairs],
                    dtype=int).reshape(-1, len(COMPS))


def shares(col, n, weights=None):
    keep = col >= 0
    counts = np.bincount(col[keep], weights=None if weights is None else weights[keep], minlength=n) + 1.0
    return counts / counts.sum()


_rng = np.random.default_rng(0)
_bi, _ri = _rng.integers(0, len(B), size=20_000), _rng.integers(0, len(R), size=20_000)
_Xr = matrix([(B[i], R[j]) for i, j in zip(_bi, _ri)])
u = {c: shares(_Xr[:, j], LEVELS[c]) for j, c in enumerate(COMPS)}
REST = [b for b in B if b["record_id"] not in ID_LINK]


def _block_on(rule):
    groups: dict = {}
    for r in R:
        if k := rule(r):
            groups.setdefault(k, []).append(r)
    return matrix([(b, r) for b in REST if (k := rule(b)) for r in groups.get(k, [])])


def _em(X, learn, max_iter=500):
    m, prior = {c: np.array([0.2, 0.8]) if LEVELS[c] == 2 else np.array([0.1, 0.2, 0.7]) for c in learn}, 0.5
    for _ in range(max_iter):
        total = np.log2(prior / (1 - prior)) + sum(
            np.where(X[:, COMPS.index(c)] >= 0, np.log2(m[c] / u[c])[np.clip(X[:, COMPS.index(c)], 0, None)], 0.0)
            for c in learn)
        p = 1.0 / (1.0 + 2.0 ** -total)
        m, new_prior = {c: shares(X[:, COMPS.index(c)], LEVELS[c], weights=p) for c in learn}, float(p.mean())
        if abs(new_prior - prior) < 1e-6:
            break
        prior = new_prior
    return m


_m1 = _em(_block_on(lambda row: row["birth_date"]), ["first_name", "last_name", "email", "phone"])
_m2 = _em(_block_on(lambda row: (clean(row["first_name"]), clean(row["last_name"]))), ["birth_date", "email", "phone"])
m = {**_m1, "birth_date": _m2["birth_date"]}
prior = round(len(REST) / sum(len(CANDS[b["record_id"]]) for b in REST), 6)


def pair_bits(b: dict, r: dict) -> float:
    total = math.log2(prior / (1 - prior))
    for c, lv in zip(COMPS, levels(compare(b, r))):
        if lv is not None:
            total += math.log2(m[c][lv] / u[c][lv])
    return total


RANKED = {}
for _b in REST:
    _scored = [(rid, pair_bits(_b, R_BY_ID[rid])) for rid in CANDS[_b["record_id"]]]
    RANKED[_b["record_id"]] = sorted(((rid, 2 ** w / (1 + 2 ** w), w) for rid, w in _scored),
                                     key=lambda t: (t[1], t[2]), reverse=True)
fs_check = {"m_dob": [round(float(x), 6) for x in m["birth_date"]],
            "u_dob": [round(float(x), 6) for x in u["birth_date"]], "prior": prior}
print("model ready:", fs_check)
