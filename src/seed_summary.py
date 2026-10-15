"""Summarize training-seed variation for the headline model into results.json ("seed_variation").

Reads results/seeds/results.json produced by
  python src/evaluate.py --tag full --results-tag seeds --models yolo11n yolo11n-seed1 yolo11n-seed2
"""
import numpy as np

from resultsio import load_results, update_results

BASE = "yolo11n"


def main():
    r = load_results("seeds")
    models = sorted(m for m in r["matrix"] if m == BASE or m.startswith(BASE + "-seed"))
    srcs = r["matrix"][models[0]]
    per_pair, below = {}, {m: 0 for m in models}
    sds = {"map50": [], "dece": [], "f1": [], "precision": []}
    for s in srcs:
        for t in srcs[s]:
            vals = {"map50": [r["matrix"][m][s][t]["map50"] for m in models],
                    "dece": [r["calibration"][m][s][t]["none"]["dece"] for m in models],
                    "f1": [r["threshold"][m][s][t]["none"]["f1"] for m in models],
                    "precision": [r["threshold"][m][s][t]["none"]["precision"] for m in models]}
            cell = {}
            for k, v in vals.items():
                v = np.array([np.nan if x is None else x for x in v], float)
                cell[k] = {"values": v.tolist(), "mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1))}
                if np.isfinite(cell[k]["sd"]):
                    sds[k].append(cell[k]["sd"])
            per_pair[f"{s}__{t}"] = cell
            if s != t:
                for m, p in zip(models, vals["precision"]):
                    if p is None or p < 0.9:
                        below[m] += 1
    # Per seed: does every cross-domain D-ECE exceed every in-domain D-ECE? Headline-pair recall loss.
    separation, rec_drop = {}, {}
    for m in models:
        c = r["calibration"][m]
        ins = [c[s][s]["none"]["dece"] for s in srcs]
        cross = [c[s][t]["none"]["dece"] for s in srcs for t in c[s] if s != t]
        separation[m] = bool(min(cross) > max(ins))
        th = r["threshold"][m]["taco"]
        rec_drop[m] = 1 - th["uavvaste"]["none"]["recall"] / th["taco"]["none"]["recall"]
    out = {"models": models, "per_pair": per_pair, "dece_separation_all_seeds": all(separation.values()),
           "dece_separation": separation, "taco_uavvaste_recall_drop": rec_drop,
           "mean_sd": {k: float(np.mean(v)) for k, v in sds.items()},
           "max_sd": {k: float(np.max(v)) for k, v in sds.items()},
           "n_cross_below_target": below}
    runs = r.get("training", {}).get("runs", {})
    out["extra_seed_train_hours"] = sum(v["train_seconds"] for k, v in runs.items() if v["model"] != BASE) / 3600
    update_results("full", {"seed_variation": out})
    print(out["mean_sd"], out["max_sd"], below)


if __name__ == "__main__":
    main()
