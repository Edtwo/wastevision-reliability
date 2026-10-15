"""How many labeled target images does target-domain recalibration need?

For every cross-domain pair and both models, refit each recalibration map on N labeled target
validation images (N in SIZES, DRAWS random draws each), re-select the 90%-precision threshold on
those images, and evaluate on the target test set. Uses cached predictions (no GPU needed).
Writes results.json key "target_size".

Usage: python src/target_size.py
"""
import numpy as np

import calibrate as cal
import evaluate as ev
import matching as mt
import threshold_transfer as tt
from resultsio import update_results

SIZES = [25, 50, 100]
DRAWS = 5
MODELS = ["yolo11n", "yolo11s"]
DOMAINS = ["taco", "uavvaste", "zerowaste"]


def run_pair(model, src, tgt):
    pis = {}
    for split in ("val", "test"):
        coco, gts = ev.load_gt("full", tgt, split)
        pis[split] = ev.per_image(coco, gts, ev.predict("full", model, src, tgt, split))
    test = pis["test"]
    ids_test = list(test)
    s_te, tp_te, b_te, _ = mt.flatten(test, ids_test, cal.CONF_FLOOR)
    n_gt = sum(test[i][3] for i in ids_test)
    val_ids = sorted(pis["val"])
    out = {}
    for n in SIZES:
        for name, cls in cal.METHODS.items():
            rows = []
            for seed in range(DRAWS):
                rng = np.random.default_rng(seed)
                ids = [val_ids[k] for k in rng.choice(len(val_ids), min(n, len(val_ids)), replace=False)]
                fs, ftp, fb = ev.calib_set(pis["val"], ids)
                try:
                    m = cls().fit(fs, ftp, fb)
                except Exception as e:  # e.g. a draw with no positives
                    rows.append({"error": str(e)})
                    continue
                sel = tt.select_threshold(m(fs, fb), ftp)
                cs = m(s_te, b_te)
                r = tt.apply_threshold(cs, tp_te, n_gt, len(ids_test), sel["threshold"])
                r.update(sel, dece=cal.dece_fast(cs, tp_te))
                rows.append(r)
            out[f"{name}_{n}"] = rows
    return out


def summarize(per_pair):
    summ = {}
    keys = next(iter(per_pair.values())).keys()
    for k in keys:
        rows = [r for p in per_pair.values() for r in p[k] if "error" not in r]
        prec = [r["precision"] for r in rows]
        reach = [r["reachable"] for r in rows]
        meets = [p is not None and np.isfinite(p) and p >= 0.9 for p in prec]
        feas = [m for m, ok in zip(meets, reach) if ok]
        prec_feas = [p for p, ok in zip(prec, reach) if ok and p is not None and np.isfinite(p)]
        summ[k] = {
            "dece": float(np.mean([r["dece"] for r in rows])),
            "f1": float(np.mean([r["f1"] for r in rows])),
            "recall": float(np.mean([r["recall"] for r in rows])),
            "fa_per_100": float(np.mean([r["fa_per_100"] for r in rows])),
            "flag_rate": float(np.mean([not ok for ok in reach])),
            # Among draws where the target sample says 90% is reachable, share that miss 90% on test.
            "false_feasible_rate": float(1 - np.mean(feas)) if feas else float("nan"),
            "meet_rate": float(np.mean(meets)),
            # Mean test precision over draws the target sample judged feasible (target is 90%).
            "precision_when_feasible": float(np.mean(prec_feas)) if prec_feas else float("nan"),
            "n_draws": len(rows),
        }
    return summ


def main():
    res = {}
    for model in MODELS:
        per_pair = {}
        for s in DOMAINS:
            for t in DOMAINS:
                if s != t:
                    per_pair[f"{s}__{t}"] = run_pair(model, s, t)
        res[model] = {"summary": summarize(per_pair), "per_pair": per_pair}
        for k, v in res[model]["summary"].items():
            print(model, k, {a: round(b, 3) for a, b in v.items()}, flush=True)
    update_results("full", {"target_size": {"sizes": SIZES, "draws": DRAWS, **res}})


if __name__ == "__main__":
    main()
