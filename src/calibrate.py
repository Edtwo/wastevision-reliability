"""Detection calibration: D-ECE (netcal) and two recalibration maps.

D-ECE: detections (after NMS, score >= CONF_FLOOR) are labelled TP/FP by IoU-0.5 matching
(matching.py). D-ECE is the confidence-only detection ECE of Kueppers et al. (2020) with
BINS equal-width bins over [0, 1]: sum_b |B_b|/N * |prec(b) - conf(b)|.

Recalibration maps, fit only on validation detections:
  temperature: p' = sigmoid(logit(p) / T), T by NLL (monotone; keeps the ranking).
  logistic_box: netcal LogisticCalibration(detection=True) on [conf, cx, cy, w, h]
                (box-dependent, Kueppers et al. 2020; can change the ranking).
"""
import numpy as np
from scipy.optimize import minimize_scalar

BINS = 10
CONF_FLOOR = 0.1
EPS = 1e-6


def dece_netcal(conf, tp, bins=BINS):
    from netcal.metrics import ECE
    if len(conf) == 0:
        return float("nan")
    return float(ECE(bins=bins, detection=True).measure(np.asarray(conf, float), np.asarray(tp, int)))


def dece_fast(conf, tp, bins=BINS):
    """Same estimator as dece_netcal, vectorised for bootstrap. Checked against netcal in evaluate.py."""
    conf = np.asarray(conf, float)
    tp = np.asarray(tp, float)
    n = len(conf)
    if n == 0:
        return float("nan")
    b = np.clip((conf * bins).astype(int), 0, bins - 1)
    cnt = np.bincount(b, minlength=bins)
    sc = np.bincount(b, weights=conf, minlength=bins)
    st = np.bincount(b, weights=tp, minlength=bins)
    m = cnt > 0
    return float(np.sum(np.abs(st[m] - sc[m])) / n)


def reliability(conf, tp, bins=BINS):
    conf = np.asarray(conf, float)
    tp = np.asarray(tp, float)
    b = np.clip((conf * bins).astype(int), 0, bins - 1)
    cnt = np.bincount(b, minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mc = np.bincount(b, weights=conf, minlength=bins) / cnt
        acc = np.bincount(b, weights=tp, minlength=bins) / cnt
    return {"count": cnt.tolist(), "conf": np.nan_to_num(mc, nan=-1).tolist(),
            "precision": np.nan_to_num(acc, nan=-1).tolist()}


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


class Temperature:
    name = "temperature"

    def fit(self, conf, tp, boxes=None):
        z, y = _logit(np.asarray(conf)), np.asarray(tp, float)

        def nll(logt):
            q = 1 / (1 + np.exp(-z / np.exp(logt)))
            q = np.clip(q, EPS, 1 - EPS)
            return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

        self.T = float(np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))
        return self

    def __call__(self, conf, boxes=None):
        return 1 / (1 + np.exp(-_logit(np.asarray(conf)) / self.T))


class LogisticBox:
    name = "logistic_box"

    def fit(self, conf, tp, boxes):
        from netcal.scaling import LogisticCalibration
        self.m = LogisticCalibration(detection=True, use_cuda=False)
        self.m.fit(self._x(conf, boxes), np.asarray(tp, int))
        return self

    @staticmethod
    def _x(conf, boxes):
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        cx = boxes[:, 0] + boxes[:, 2] / 2
        cy = boxes[:, 1] + boxes[:, 3] / 2
        return np.stack([np.clip(conf, EPS, 1 - EPS), cx, cy, boxes[:, 2], boxes[:, 3]], 1)

    def __call__(self, conf, boxes):
        return np.asarray(self.m.transform(self._x(conf, boxes)), float).reshape(-1)


METHODS = {"temperature": Temperature, "logistic_box": LogisticBox}
