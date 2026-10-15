"""Run every trained model on every domain's val/test split and compute all reliability metrics.

Writes results/<results-file> keys: data, matrix, calibration, threshold, reliability, checks.
Raw predictions are cached in results/preds/<tag>/ so metrics can be recomputed without the GPU.

Usage: python src/evaluate.py --tag full --models yolo11n yolo11s [--domains taco uavvaste zerowaste]
"""
import argparse
import contextlib
import glob
import io
import json
import os
import time

import numpy as np

import bootstrap as bs
import calibrate as cal
import matching as mt
import threshold_transfer as tt
from resultsio import update_results

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_TARGET = 50
TARGET_DRAWS = 5


def data_root(tag):
    return os.path.join(ROOT, "data", "yolo_smoke" if tag == "smoke" else "yolo")


def load_gt(tag, domain, split):
    coco = json.load(open(os.path.join(data_root(tag), domain, f"{split}_coco.json")))
    gts = {im["id"]: [] for im in coco["images"]}
    for a in coco["annotations"]:
        gts[a["image_id"]].append(a["bbox"])
    gts = {k: np.asarray(v, float).reshape(-1, 4) for k, v in gts.items()}
    return coco, gts


def predict(tag, model, src, tgt, split):
    out_dir = os.path.join(ROOT, "results", "preds", tag)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{model}_{src}__{tgt}_{split}.json")
    if os.path.exists(path):
        return json.load(open(path))
    from ultralytics import YOLO
    weights = os.path.join(ROOT, "runs", tag, f"{model}_{src}", "weights", "best.pt")
    coco, _ = load_gt(tag, tgt, split)
    img_dir = os.path.join(data_root(tag), tgt, "images", split)
    net = YOLO(weights)
    dets = []
    ims = coco["images"]
    for k in range(0, len(ims), 32):
        chunk = ims[k:k + 32]
        res = net.predict([os.path.join(img_dir, im["file_name"]) for im in chunk], imgsz=640, conf=0.001,
                          iou=0.7, max_det=300, verbose=False, batch=32)
        for im, r in zip(chunk, res):
            xyxy = r.boxes.xyxy.cpu().numpy()
            sc = r.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), s in zip(xyxy, sc):
                dets.append({"image_id": im["id"], "category_id": 1,
                             "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(s)})
    json.dump(dets, open(path, "w"))
    return dets


def coco_map(coco_gt, dets):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if not dets:
        return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO()
        g.dataset = coco_gt
        g.createIndex()
        d = g.loadRes(dets)
        e = COCOeval(g, d, "bbox")
        e.evaluate(); e.accumulate(); e.summarize()
    return float(e.stats[1]), float(e.stats[0])


def per_image(coco, gts, dets):
    preds = {}
    for d in dets:
        p = preds.setdefault(d["image_id"], {"boxes": [], "scores": []})
        p["boxes"].append(d["bbox"]); p["scores"].append(d["score"])
    m = mt.match_split(preds, gts)
    size = {im["id"]: np.array([im["width"], im["height"]] * 2, float) for im in coco["images"]}
    return {i: (s, tp, b / size[i], n) for i, (s, tp, b, n) in m.items()}


def calib_set(pi, ids=None):
    s, tp, b, _ = mt.flatten(pi, ids, cal.CONF_FLOOR)
    return s, tp, b


def evaluate_pair(src_val, tgt_val, tgt_test, n_boot):
    """All calibration + threshold metrics for one (model, source, target) cell."""
    out_cal, out_thr, rel = {}, {}, {}
    test_ids = list(tgt_test)

    def test_arrays(ids):
        s, tp, b, _ = mt.flatten(tgt_test, ids, cal.CONF_FLOOR)
        return s, tp, b

    def score_fn(mapper):
        cache = {}
        s_all, tp_all, b_all, idx_all = mt.flatten(tgt_test, test_ids, cal.CONF_FLOOR)
        cs_all = mapper(s_all, b_all) if mapper else s_all
        for k, i in enumerate(test_ids):
            m = idx_all == k
            cache[i] = (cs_all[m], tp_all[m])
        return cache

    def metrics(mapper, fit_scores, fit_tp, fit_boxes, boot):
        fs = mapper(fit_scores, fit_boxes) if mapper else fit_scores
        sel = tt.select_threshold(fs, fit_tp)
        cache = score_fn(mapper)

        def gather(ids):
            cs = np.concatenate([cache[i][0] for i in ids])
            tp = np.concatenate([cache[i][1] for i in ids])
            return cs, tp

        cs, tp = gather(test_ids)
        n_gt = sum(tgt_test[i][3] for i in test_ids)
        d = {"dece": cal.dece_netcal(cs, tp), "dece_fast": cal.dece_fast(cs, tp), "n_det": int(len(cs))}
        r = dict(sel, **tt.apply_threshold(cs, tp, n_gt, len(test_ids), sel["threshold"]))
        if boot:
            d["dece_ci"] = bs.ci(lambda ids: cal.dece_fast(*gather(ids)), test_ids, n_boot)

            def f1(ids):
                c, t = gather(ids)
                return tt.apply_threshold(c, t, sum(tgt_test[i][3] for i in ids), len(ids), sel["threshold"])["f1"]
            r["f1_ci"] = bs.ci(f1, test_ids, n_boot)
        return d, r, cal.reliability(cs, tp)

    vs, vtp, vb = calib_set(src_val)
    out_cal["none"], out_thr["none"], rel["none"] = metrics(None, vs, vtp, vb, True)
    for name, cls in cal.METHODS.items():
        m = cls().fit(vs, vtp, vb)
        out_cal[f"source_{name}"], out_thr[f"source_{name}"], rel[f"source_{name}"] = metrics(m, vs, vtp, vb, True)
    # Target-domain recalibration with N_TARGET labelled target-val images (5 random draws).
    tv_ids = sorted(tgt_val)
    for name, cls in cal.METHODS.items():
        draws_c, draws_t = [], []
        for seed in range(TARGET_DRAWS):
            rng = np.random.default_rng(seed)
            ids = [tv_ids[k] for k in rng.choice(len(tv_ids), min(N_TARGET, len(tv_ids)), replace=False)]
            ts, ttp, tb = calib_set(tgt_val, ids)
            try:
                m = cls().fit(ts, ttp, tb)
                c, r, rl = metrics(m, ts, ttp, tb, seed == 0)
            except Exception as e:  # e.g. a draw with no positives
                c, r, rl = {"error": str(e)}, {"error": str(e)}, None
            draws_c.append(c); draws_t.append(r)
            if seed == 0:
                rel[f"target_{name}"] = rl
        key = f"target_{name}"
        out_cal[key] = summarize_draws(draws_c, ["dece"])
        out_thr[key] = summarize_draws(draws_t, ["threshold", "precision", "recall", "f1", "fa_per_100"])
    return out_cal, out_thr, rel


def summarize_draws(draws, keys):
    ok = [d for d in draws if "error" not in d]
    out = dict(ok[0]) if ok else {"error": draws[0].get("error")}
    out["n_draws"] = len(ok)
    if ok and "reachable" in ok[0]:
        out["reachable_rate"] = float(np.mean([bool(d["reachable"]) for d in ok]))
    for k in keys:
        v = np.array([d[k] for d in ok if d.get(k) is not None], float)
        v = v[np.isfinite(v)]
        if len(v):
            out[k + "_mean"] = float(v.mean())
            out[k + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--models", nargs="+", default=["yolo11n", "yolo11s"])
    ap.add_argument("--domains", nargs="+", default=["taco", "uavvaste", "zerowaste"])
    ap.add_argument("--boot", type=int, default=bs.B)
    ap.add_argument("--results-tag", default=None, help="write to results/<results-tag>/ (default: same as --tag)")
    a = ap.parse_args()
    t0 = time.time()
    res = {"matrix": {}, "calibration": {}, "threshold": {}, "reliability": {}, "checks": {}}
    data = {}
    for d in a.domains:
        rep = os.path.join(data_root(a.tag), d, "prepare_report.json")
        if os.path.exists(rep):
            data[d] = json.load(open(rep))
    for d in data:
        sides = []
        for s in ("train", "val", "test"):
            c = json.load(open(os.path.join(data_root(a.tag), d, f"{s}_coco.json")))
            sides += [float(np.sqrt(x["bbox"][2] * x["bbox"][3])) for x in c["annotations"]]
        data[d]["median_box_side_px"] = float(np.median(sides))
    taco_rep = os.path.join(ROOT, "data", "raw", "taco", "images", "download_report.json")
    if "taco" in data and os.path.exists(taco_rep):
        rep = json.load(open(taco_rep))
        anns = json.load(open(os.path.join(ROOT, "data", "raw", "taco_repo", "data", "annotations.json")))
        n640 = sum(1 for im in anns["images"] if im.get("flickr_640_url"))
        data["taco"]["download"] = {"total": rep["total"], "missing": rep["missing"],
                                    "flickr_640_rendition": n640, "original_file": rep["total"] - n640}
    res["data"] = data
    train = {}
    for meta in sorted(glob.glob(os.path.join(ROOT, "runs", a.tag, "*", "train_meta.json"))):
        m = json.load(open(meta))
        if m["model"] in a.models:
            train[f"{m['model']}_{m['domain']}"] = m
    res["training"] = {"runs": train, "total_hours": sum(m["train_seconds"] for m in train.values()) / 3600}
    gt = {(d, s): load_gt(a.tag, d, s) for d in a.domains for s in ("val", "test")}
    max_ap_gap = 0.0
    max_ece_gap = 0.0
    for model in a.models:
        for src in a.domains:
            w = os.path.join(ROOT, "runs", a.tag, f"{model}_{src}", "weights", "best.pt")
            done = os.path.join(ROOT, "runs", a.tag, f"{model}_{src}", "train_meta.json")
            if not os.path.exists(w) or not os.path.exists(done):  # train_meta.json marks a finished run
                print(f"skip {model}_{src}: training not finished", flush=True)
                continue
            pis = {}
            for tgt in a.domains:
                for split in ("val", "test"):
                    coco, gts = gt[(tgt, split)]
                    dets = predict(a.tag, model, src, tgt, split)
                    pis[(tgt, split)] = per_image(coco, gts, dets)
            for tgt in a.domains:
                coco, _ = gt[(tgt, "test")]
                dets = predict(a.tag, model, src, tgt, "test")
                m50, m5095 = coco_map(coco, dets)
                pi = pis[(tgt, "test")]
                own = mt.ap50(pi)
                max_ap_gap = max(max_ap_gap, abs(own - m50))
                cell = {"map50": m50, "map50_95": m5095, "ap50_own": own,
                        "map50_ci": bs.ci(lambda ids: mt.ap50(pi, ids), list(pi), a.boot)}
                res["matrix"].setdefault(model, {}).setdefault(src, {})[tgt] = cell
                c, t, rel = evaluate_pair(pis[(src, "val")], pis[(tgt, "val")], pi, a.boot)
                max_ece_gap = max(max_ece_gap, max(abs(v["dece"] - v["dece_fast"]) for v in c.values()
                                                   if "dece" in v and np.isfinite(v["dece"])))
                res["calibration"].setdefault(model, {}).setdefault(src, {})[tgt] = c
                res["threshold"].setdefault(model, {}).setdefault(src, {})[tgt] = t
                res["reliability"].setdefault(model, {}).setdefault(src, {})[tgt] = rel
                print(f"{model} {src}->{tgt}: mAP50={m50:.3f} D-ECE={c['none']['dece']:.3f} "
                      f"F1={t['none']['f1']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    res["checks"] = {"max_abs_ap50_own_vs_pycocotools": max_ap_gap, "max_abs_dece_fast_vs_netcal": max_ece_gap}
    res["protocol"] = {"iou_match": mt.IOU_THR, "max_det_eval": mt.MAX_DET, "conf_floor_calibration": cal.CONF_FLOOR,
                       "dece_bins": cal.BINS, "target_precision": tt.TARGET_PRECISION, "n_target_images": N_TARGET,
                       "target_draws": TARGET_DRAWS, "bootstrap_resamples": a.boot, "bootstrap_seed": bs.SEED,
                       "predict_conf": 0.001, "predict_nms_iou": 0.7, "imgsz": 640}
    update_results(a.results_tag or a.tag, res)
    print(f"done in {time.time() - t0:.0f}s; checks {res['checks']}", flush=True)


if __name__ == "__main__":
    main()
