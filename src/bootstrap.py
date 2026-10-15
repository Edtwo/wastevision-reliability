"""Percentile bootstrap over test images (B resamples, seed 0)."""
import numpy as np

B = 1000
SEED = 0


def resample_ids(ids, b=B, seed=SEED):
    rng = np.random.default_rng(seed)
    ids = list(ids)
    n = len(ids)
    for _ in range(b):
        yield [ids[k] for k in rng.integers(0, n, n)]


def ci(stat_fn, ids, b=B, seed=SEED):
    vals = np.array([stat_fn(r) for r in resample_ids(ids, b, seed)], float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
