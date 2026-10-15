"""Baseline: spend the labeled target budget on fine-tuning instead of recalibration.

For each cross-domain pair (YOLO11n), draw 100 target-validation images (seed 0): 50 are used to
fine-tune the source model (FT_EPOCHS epochs), 50 held out to select the 90%-precision threshold
(and the checkpoint). The comparison spends the same 100 images on recalibration: both maps are fit
and the threshold re-selected on all 100. Everything is evaluated on the target test set.
Writes results.json key "fewshot".

Usage: python src/finetune_target.py
"""
import json
import os
import shutil
import time

import numpy as np

import calibrate as cal
import evaluate as ev
import matching as mt
import threshold_transfer as tt
from resultsio import ROOT, update_results

MODEL = "yolo11n"
DOMAINS = ["taco", "uavvaste", "zerowaste"]
N_FT, N_HOLD = 50, 50
FT_EPOCHS = 30
SEED = 0


def split_ids(tgt):
    coco, _ = ev.load_gt("full", tgt, "val")
    ids = sorted(im["id"] for im in coco["images"])
    rng = np.random.default_rng(SEED)
    pick = [ids[k] for k in rng.choice(len(ids), N_FT + N_HOLD, replace=False)]
    return coco, pick[:N_FT], pick[N_FT:]


def build_fewshot_dataset(tgt, coco, ft_ids, hold_ids):
    base = os.path.join(ROOT, "data", "yolo_fewshot", tgt)
    src_dir = os.path.join(ROOT, "data", "yolo", tgt)
    byid = {im["id"]: im for im in coco["images"]}
    for split, ids in (("train", ft_ids), ("val", hold_ids)):
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(base, kind, split), exist_ok=True)
        for i in ids:
            f = byid[i]["file_name"]
            shutil.copy(os.path.join(src_dir, "images", "val", f), os.path.join(base, "images", split, f))
            lab = f.rsplit(".", 1)[0] + ".txt"
            shutil.copy(os.path.join(src_dir, "labels", "val", lab), os.path.join(base, "labels", split, lab))
    cfg = os.path.join(ROOT, "configs", f"fewshot_{tgt}.yaml")
    with open(cfg, "w") as fh:
        fh.write(f"path: {base}\ntrain: images/train\nval: images/val\nnames:\n  0: waste\n")
    return cfg


def predict_with(weights, coco, img_dir):
    from ultralytics import YOLO
    net = YOLO(weights)
    dets = []
    ims = coco["images"]
    for k in range(0, len(ims), 32):
        chunk = ims[k:k + 32]
        res = net.predict([os.path.join(img_dir, im["file_name"]) for im in chunk], imgsz=640, conf=0.001,
                          iou=0.7, max_det=300, verbose=False, batch=32)
        for im, r in zip(chunk, res):
            for (x1, y1, x2, y2), s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                dets.append({"image_id": im["id"], "category_id": 1,
                             "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(s)})
    return dets


def subset(coco, ids):
    keep = set(ids)
    return {"images": [im for im in coco["images"] if im["id"] in keep],
            "annotations": [a for a in coco["annotations"] if a["image_id"] in keep],
            "categories": coco["categories"]}


def evaluate_scores(fit_pi, test_pi, mapper=None):
    fs, ftp, fb, _ = mt.flatten(fit_pi, None, cal.CONF_FLOOR)
    if mapper is not None:
        mapper = mapper().fit(fs, ftp, fb)
        fs = mapper(fs, fb)
    sel = tt.select_threshold(fs, ftp)
    ids = list(test_pi)
    s, tp, b, _ = mt.flatten(test_pi, ids, cal.CONF_FLOOR)
    if mapper is not None:
        s = mapper(s, b)
    r = tt.apply_threshold(s, tp, sum(test_pi[i][3] for i in ids), len(ids), sel["threshold"])
    r.update(sel, dece=cal.dece_fast(s, tp))
    return r


def gts_of(coco):
    g = {im["id"]: [] for im in coco["images"]}
    for a in coco["annotations"]:
        g[a["image_id"]].append(a["bbox"])
    return {k: np.asarray(v, float).reshape(-1, 4) for k, v in g.items()}


def main():
    from ultralytics import YOLO
    out = {"protocol": {"model": MODEL, "n_finetune": N_FT, "n_holdout": N_HOLD, "epochs": FT_EPOCHS,
                        "seed": SEED, "draws": 1}, "pairs": {}}
    test_cache = {}
    for tgt in DOMAINS:
        val_coco, ft_ids, hold_ids = split_ids(tgt)
        cfg = build_fewshot_dataset(tgt, val_coco, ft_ids, hold_ids)
        hold_coco = subset(val_coco, hold_ids)
        both_coco = subset(val_coco, ft_ids + hold_ids)
        test_coco, test_gts = ev.load_gt("full", tgt, "test")
        for src in DOMAINS:
            if src == tgt:
                continue
            t0 = time.time()
            name = f"{MODEL}_{src}_to_{tgt}"
            w0 = os.path.join(ROOT, "runs", "full", f"{MODEL}_{src}", "weights", "best.pt")
            YOLO(w0).train(data=cfg, epochs=FT_EPOCHS, imgsz=640, batch=16, seed=SEED, deterministic=True,
                           project=os.path.join(ROOT, "runs", "fewshot"), name=name, exist_ok=True,
                           workers=4, cache="ram", plots=False, verbose=False, single_cls=True)
            w = os.path.join(ROOT, "runs", "fewshot", name, "weights", "best.pt")
            dets_test = predict_with(w, test_coco, os.path.join(ROOT, "data", "yolo", tgt, "images", "test"))
            dets_hold = predict_with(w, hold_coco, os.path.join(ROOT, "data", "yolo", tgt, "images", "val"))
            m50, m5095 = ev.coco_map(test_coco, dets_test)
            ft = evaluate_scores(ev.per_image(hold_coco, gts_of(hold_coco), dets_hold),
                                 ev.per_image(test_coco, test_gts, dets_test))
            ft.update(map50=m50, map50_95=m5095, train_seconds=round(time.time() - t0, 1))
            # Same 100 labeled images spent on recalibration of the unchanged source model.
            src_val = ev.predict("full", MODEL, src, tgt, "val")
            keep = set(ft_ids + hold_ids)
            src_fit = ev.per_image(both_coco, gts_of(both_coco), [d for d in src_val if d["image_id"] in keep])
            src_test = ev.per_image(test_coco, test_gts, ev.predict("full", MODEL, src, tgt, "test"))
            rec = {k: evaluate_scores(src_fit, src_test, cls) for k, cls in cal.METHODS.items()}
            rec["none"] = evaluate_scores(src_fit, src_test)
            out["pairs"][f"{src}__{tgt}"] = {"finetune": ft, "recal_100": rec}
            print(name, "FT", {k: round(v, 3) for k, v in ft.items() if isinstance(v, float)},
                  "| recal LB", {k: round(v, 3) for k, v in rec["logistic_box"].items() if isinstance(v, float)},
                  flush=True)
    pairs = out["pairs"].values()

    def avg(get):
        v = [get(p) for p in pairs]
        v = [x for x in v if x is not None and np.isfinite(x)]
        return float(np.mean(v)) if v else float("nan")

    summ = {}
    for key, get in [("finetune", lambda p: p["finetune"]), ("recal_ts", lambda p: p["recal_100"]["temperature"]),
                     ("recal_lb", lambda p: p["recal_100"]["logistic_box"]), ("threshold_only", lambda p: p["recal_100"]["none"])]:
        summ[key] = {m: avg(lambda p, m=m: get(p)[m]) for m in ("precision", "recall", "f1", "fa_per_100", "dece")}
        summ[key]["n_meet"] = int(sum(1 for p in pairs if (get(p)["precision"] or 0) >= 0.9))
        summ[key]["n_flag"] = int(sum(1 for p in pairs if not get(p)["reachable"]))
    summ["finetune"]["map50"] = avg(lambda p: p["finetune"]["map50"])
    summ["finetune"]["train_minutes_total"] = sum(p["finetune"]["train_seconds"] for p in pairs) / 60
    out["summary"] = summ
    print(json.dumps(summ, indent=1))
    update_results("full", {"fewshot": out})


if __name__ == "__main__":
    main()
