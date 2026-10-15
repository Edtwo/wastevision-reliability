"""Single entry point for reading/writing results JSON (full -> results/results.json)."""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def results_path(tag):
    if tag == "full":
        return os.path.join(ROOT, "results", "results.json")
    return os.path.join(ROOT, "results", tag, "results.json")


def _clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def load_results(tag):
    p = results_path(tag)
    return json.load(open(p)) if os.path.exists(p) else {}


def update_results(tag, new):
    p = results_path(tag)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    cur = load_results(tag)
    cur.update(_clean(new))
    json.dump(cur, open(p, "w"), indent=1)
    return p
