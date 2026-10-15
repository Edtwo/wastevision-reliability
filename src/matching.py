"""Shared detection matching and fast AP@50 used by calibration, thresholds and bootstrap.

Matching follows COCO: per image, detections are processed in descending score order (top
MAX_DET kept) and each is matched to the unmatched ground-truth box with the highest IoU,
provided IoU >= 0.5. A matched detection is a true positive (label 1), otherwise a false
positive (label 0).
"""
import numpy as np

MAX_DET = 100
IOU_THR = 0.5


def iou_xywh(a, b):
    """IoU matrix between boxes a [N,4] and b [M,4] in xywh."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax1, ay1 = a[:, 0], a[:, 1]
    ax2, ay2 = ax1 + a[:, 2], ay1 + a[:, 3]
    bx1, by1 = b[:, 0], b[:, 1]
    bx2, by2 = bx1 + b[:, 2], by1 + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(ax1[:, None], bx1[None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(ay1[:, None], by1[None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)


def match_image(boxes, scores, gt, iou_thr=IOU_THR, max_det=MAX_DET):
    """Return (scores_sorted, tp_flags, kept_boxes) for one image."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float)
    gt = np.asarray(gt, dtype=float).reshape(-1, 4)
    order = np.argsort(-scores, kind="stable")[:max_det]
    boxes, scores = boxes[order], scores[order]
    ious = iou_xywh(boxes, gt)
    used = np.zeros(len(gt), bool)
    tp = np.zeros(len(boxes), np.int8)
    for i in range(len(boxes)):
        if len(gt) == 0:
            break
        cand = np.where(~used, ious[i], -1)
        j = int(np.argmax(cand))
        if cand[j] >= iou_thr:
            used[j] = True
            tp[i] = 1
    return scores, tp, boxes


def match_split(preds, gts):
    """preds/gts: dict image_id -> arrays. Returns per-image list of (scores, tp, boxes, n_gt)."""
    out = {}
    for iid, g in gts.items():
        p = preds.get(iid, {"boxes": [], "scores": []})
        s, tp, b = match_image(p["boxes"], p["scores"], g)
        out[iid] = (s, tp, b, len(g))
    return out


def ap50(per_image, ids=None):
    """COCO-style 101-point interpolated AP at IoU 0.5 over the given image ids (repeats allowed)."""
    ids = list(per_image) if ids is None else ids
    scores = np.concatenate([per_image[i][0] for i in ids]) if ids else np.zeros(0)
    tp = np.concatenate([per_image[i][1] for i in ids]) if ids else np.zeros(0)
    n_gt = sum(per_image[i][3] for i in ids)
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    tp = tp[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, rs, side="left")
    q = np.array([prec[k] if k < len(prec) else 0.0 for k in idx])
    return float(q.mean())


def flatten(per_image, ids=None, min_score=0.0):
    """Concatenate (scores, tp, boxes, image_index) over ids, keeping scores >= min_score."""
    ids = list(per_image) if ids is None else ids
    S, T, B, I = [], [], [], []
    for k, i in enumerate(ids):
        s, tp, b, _ = per_image[i]
        m = s >= min_score
        S.append(s[m]); T.append(tp[m]); B.append(b[m]); I.append(np.full(m.sum(), k))
    if not S:
        return np.zeros(0), np.zeros(0, np.int8), np.zeros((0, 4)), np.zeros(0, int)
    return np.concatenate(S), np.concatenate(T), np.concatenate(B), np.concatenate(I)
