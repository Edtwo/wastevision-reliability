"""Alert-threshold selection and transfer.

Selection: on a labelled fitting set, the alert threshold t is the lowest detection score
such that precision over all detections with score >= t is at least TARGET_PRECISION
(i.e. the highest-recall operating point that meets the target). If no point meets the
target, t is set above the highest score (no alerts) and `reachable` is False.

Transfer: t is applied unchanged to another set; we report precision, recall, F1 and false
alarms (unmatched detections) per 100 images.
"""
import numpy as np

TARGET_PRECISION = 0.90


def select_threshold(scores, tp, target=TARGET_PRECISION):
    scores = np.asarray(scores, float)
    tp = np.asarray(tp, float)
    if len(scores) == 0:
        return {"threshold": 1.0 + 1e-6, "reachable": False}
    order = np.argsort(-scores, kind="mergesort")
    s, t = scores[order], tp[order]
    prec = np.cumsum(t) / np.arange(1, len(t) + 1)
    # Ties: a threshold admits every detection with that score, so only evaluate at tie ends.
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    ok = np.where((prec >= target) & last_of_tie)[0]
    if len(ok) == 0:
        return {"threshold": float(s[0]) + 1e-6, "reachable": False}
    return {"threshold": float(s[ok[-1]]), "reachable": True}


def apply_threshold(scores, tp, n_gt, n_images, thr):
    scores = np.asarray(scores, float)
    tp = np.asarray(tp, float)
    keep = scores >= thr
    n_tp = float(tp[keep].sum())
    n_fp = float(keep.sum() - n_tp)
    precision = n_tp / (n_tp + n_fp) if n_tp + n_fp > 0 else float("nan")
    recall = n_tp / n_gt if n_gt > 0 else float("nan")
    f1 = 2 * n_tp / (2 * n_tp + n_fp + (n_gt - n_tp)) if n_gt + n_fp > 0 else float("nan")
    return {"precision": precision, "recall": recall, "f1": f1,
            "fa_per_100": 100.0 * n_fp / max(n_images, 1), "alerts": int(keep.sum())}
