"""Fine-tune COCO-pretrained YOLO11 on one domain (class-agnostic "waste").

Usage: python src/train.py --model yolo11n --domain taco --epochs 60 [--smoke]
Weights land in runs/<tag>/<model>_<domain>/weights/best.pt.
"""
import argparse
import json
import os
import time

from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    tag = "smoke" if a.smoke else "full"
    cfg = os.path.join(ROOT, "configs", f"{a.domain}{'_smoke' if a.smoke else ''}.yaml")
    t0 = time.time()
    model = YOLO(f"{a.model}.pt")
    model.train(data=cfg, epochs=a.epochs, imgsz=640, batch=a.batch, seed=0, deterministic=True,
                project=os.path.join(ROOT, "runs", tag), name=f"{a.model}_{a.domain}", exist_ok=True,
                workers=8, cache="ram", plots=False, verbose=False, single_cls=True)
    meta = {"model": a.model, "domain": a.domain, "epochs": a.epochs, "batch": a.batch, "imgsz": 640,
            "seed": 0, "train_seconds": round(time.time() - t0, 1)}
    out = os.path.join(ROOT, "runs", tag, f"{a.model}_{a.domain}", "train_meta.json")
    json.dump(meta, open(out, "w"), indent=1)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
