"""Build class-agnostic "waste" datasets (YOLO labels + COCO ground truth) for each domain.

Every image is resized once so its longest side is 640 px (the training/eval resolution);
boxes are rescaled to match. This makes YOLO's own 640 letterbox a no-op and keeps the
COCO ground truth used for evaluation in the same pixel frame as the predictions.

Splits: official where they exist (ZeroWaste-f train/val/test, UAVVaste distribution file),
otherwise a fixed 70/10/20 split with seed 0 (TACO). Split files are written to configs/splits/.

Usage: python src/prepare_data.py [--domains taco uavvaste zerowaste] [--limit N]
"""
import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "yolo")
SPLITS_DIR = os.path.join(ROOT, "configs", "splits")
MAX_SIDE = 640
SPLITS = ("train", "val", "test")
SUFFIX = ""
EXIF_FRAME_DOMAINS = {"taco"}


def coco_records(ann_path, img_dir):
    """Yield (src_path, ann_w, ann_h, [xywh boxes]) from a COCO file, all categories merged."""
    d = json.load(open(ann_path))
    boxes = {}
    for a in d["annotations"]:
        boxes.setdefault(a["image_id"], []).append(a["bbox"])
    for im in d["images"]:
        yield im["file_name"], os.path.join(img_dir, im["file_name"]), im["width"], im["height"], boxes.get(im["id"], [])


def taco():
    recs = list(coco_records(os.path.join(RAW, "taco_repo", "data", "annotations.json"),
                             os.path.join(RAW, "taco", "images")))
    names = sorted(r[0] for r in recs)
    rng = random.Random(0)
    rng.shuffle(names)
    n = len(names)
    cut1, cut2 = int(0.7 * n), int(0.8 * n)
    split_of = {k: "train" for k in names[:cut1]}
    split_of.update({k: "val" for k in names[cut1:cut2]})
    split_of.update({k: "test" for k in names[cut2:]})
    return [(split_of[r[0]],) + r for r in recs]


def uavvaste():
    base = os.path.join(RAW, "uavvaste")
    img_dir = find_dir(base, "images") or base
    ann = find_file(base, "annotations.json") or os.path.join(RAW, "uavvaste_repo", "annotations", "annotations.json")
    dist = json.load(open(os.path.join(RAW, "uavvaste_repo", "annotations", "train_val_test_distribution_file.json")))
    split_of = {f: s for s in SPLITS for f in dist[s]}
    return [(split_of[r[0]],) + r for r in coco_records(ann, img_dir) if r[0] in split_of]


def zerowaste():
    base = find_dir(os.path.join(RAW, "zerowaste"), "splits_final_deblurred")
    out = []
    for s in SPLITS:
        sdir = os.path.join(base, s)
        out += [(s,) + r for r in coco_records(os.path.join(sdir, "labels.json"), os.path.join(sdir, "data"))]
    return out


def find_dir(base, name):
    for dp, dns, _ in os.walk(base):
        if name in dns:
            return os.path.join(dp, name)
    return None


def find_file(base, name):
    for dp, _, fns in os.walk(base):
        if name in fns:
            return os.path.join(dp, name)
    return None


def process(domain, rec, idx):
    split, fname, src, aw, ah, boxes = rec
    if not os.path.exists(src):
        return None, "missing"
    try:
        # TACO boxes are in the EXIF-corrected frame; UAVVaste and ZeroWaste boxes are in the raw frame.
        im = Image.open(src)
        if domain in EXIF_FRAME_DOMAINS:
            im = ImageOps.exif_transpose(im)
        im.load()
    except Exception:
        return None, "unreadable"
    w, h = im.size
    # Downloaded renditions (e.g. TACO 640px) differ in size; boxes are in the annotation frame.
    if abs(w / h - aw / ah) > 0.02:
        return None, "orientation_mismatch"
    s = MAX_SIDE / max(w, h)
    nw, nh = round(w * s), round(h * s)
    im = im.convert("RGB").resize((nw, nh), Image.BILINEAR)
    sx, sy = nw / aw, nh / ah
    stem = f"{idx:06d}"
    im.save(os.path.join(OUT, domain, "images", split, stem + ".jpg"), quality=95)
    sboxes = []
    for x, y, bw, bh in boxes:
        x, y, bw, bh = x * sx, y * sy, bw * sx, bh * sy
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(nw, x + bw), min(nh, y + bh)
        if x1 - x0 >= 1 and y1 - y0 >= 1:
            sboxes.append([x0, y0, x1 - x0, y1 - y0])
    with open(os.path.join(OUT, domain, "labels", split, stem + ".txt"), "w") as f:
        for x, y, bw, bh in sboxes:
            f.write(f"0 {(x + bw / 2) / nw:.6f} {(y + bh / 2) / nh:.6f} {bw / nw:.6f} {bh / nh:.6f}\n")
    return {"split": split, "file": stem + ".jpg", "source": fname, "w": nw, "h": nh, "boxes": sboxes}, "ok"


def build(domain, recs, limit=None):
    for s in SPLITS:
        os.makedirs(os.path.join(OUT, domain, "images", s), exist_ok=True)
        os.makedirs(os.path.join(OUT, domain, "labels", s), exist_ok=True)
    recs = sorted(recs, key=lambda r: r[1])
    if limit:
        recs = [r for s in SPLITS for r in [x for x in recs if x[0] == s][:limit]]
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(lambda ir: process(domain, ir[1], ir[0]), enumerate(recs)))
    status = {}
    for _, st in res:
        status[st] = status.get(st, 0) + 1
    kept = [r for r, st in res if r]
    os.makedirs(SPLITS_DIR, exist_ok=True)
    report = {"domain": domain, "status": status, "splits": {}}
    for s in SPLITS:
        items = [r for r in kept if r["split"] == s]
        with open(os.path.join(SPLITS_DIR, f"{domain}{SUFFIX}_{s}.txt"), "w") as f:
            f.write("\n".join(r["source"] for r in items) + "\n")
        coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "waste"}]}
        aid = 1
        for i, r in enumerate(items):
            coco["images"].append({"id": i, "file_name": r["file"], "width": r["w"], "height": r["h"]})
            for b in r["boxes"]:
                coco["annotations"].append({"id": aid, "image_id": i, "category_id": 1, "bbox": b,
                                            "area": b[2] * b[3], "iscrowd": 0})
                aid += 1
        json.dump(coco, open(os.path.join(OUT, domain, f"{s}_coco.json"), "w"))
        report["splits"][s] = {"images": len(items), "boxes": len(coco["annotations"])}
    with open(os.path.join(ROOT, "configs", f"{domain}{SUFFIX}.yaml"), "w") as f:
        f.write(f"path: {os.path.join(OUT, domain)}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                "names:\n  0: waste\n")
    json.dump(report, open(os.path.join(OUT, domain, "prepare_report.json"), "w"), indent=1)
    print(json.dumps(report), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=["taco", "uavvaste", "zerowaste"])
    ap.add_argument("--limit", type=int, default=None, help="images per split (smoke test)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    global OUT, SUFFIX
    if a.out:
        OUT = os.path.abspath(a.out)
        SUFFIX = "_smoke"
    readers = {"taco": taco, "uavvaste": uavvaste, "zerowaste": zerowaste}
    for d in a.domains:
        build(d, readers[d](), a.limit)


if __name__ == "__main__":
    main()
