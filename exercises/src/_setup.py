# Setup: run this cell first. It defines the data loader and the `check` helper. You don't need to edit it.
import json
import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

CONFIG = __CONFIG__
EXPECTED = __EXPECTED__
SYSTEMS = ["crm", "common_app", "test_scores", "legacy_sis"]   # registry ID columns: crm_id, ...


def load(name: str) -> pd.DataFrame:
    """Read a CSV from data/. Every column is text; a missing value is an empty string ''."""
    for base in (Path("data"), Path("exercises/data"), Path("../data")):   # notebook folder, repo root, solutions/
        if (base / name).exists():
            return pd.read_csv(base / name, dtype=str, keep_default_na=False)
    if CONFIG.get("repo"):
        url = f"https://raw.githubusercontent.com/{CONFIG['repo']}/{CONFIG.get('branch', 'main')}/exercises/data/{name}"
        return pd.read_csv(url, dtype=str, keep_default_na=False)
    raise FileNotFoundError(
        f"Can't find data/{name}. Download the exercise zip (it contains data/) and open this notebook from that folder.")


def _expected(key):
    v = EXPECTED
    for part in key.split("."):
        v = v[part]
    return v


def _empty(v):
    return v is None or (isinstance(v, (list, tuple)) and len(v) > 0 and all(x is None for x in v))


def _close(a, b, tol):
    if isinstance(b, float) and isinstance(a, (int, float)):
        return abs(a - b) <= tol
    if isinstance(b, dict) and isinstance(a, dict):
        return set(map(str, a)) == set(b) and all(_close(a[k], b[str(k)], tol) for k in a)
    if isinstance(b, list) and isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    return a == b


def check(label, got, key, tol=0.0, hint=""):
    """got: a value, or a function returning it (so errors are caught). key: which expected value."""
    try:
        value = got() if callable(got) else got
    except Exception as e:  # your code raised: show it, keep the notebook running
        print(f"❌ {label}: your code raised {type(e).__name__}: {e}")
        return
    if _empty(value):
        print(f"⏳ {label}: not done yet")
        return
    ok = _close(value, _expected(key), tol)
    print(f"✅ {label}" if ok else f"❌ {label}: got {value!r}" + (f". Hint: {hint}" if hint else ""))
