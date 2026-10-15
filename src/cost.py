"""Deployment cost: latency, peak GPU memory, params, FLOPs (writes results 'cost' key).

Latency: batch 1, 640x640 input tensor already on the GPU, FP32, Conv+BN fused, after 50 warm-up passes,
median over 200 timed forward passes with CUDA synchronisation (network only, NMS excluded).
End-to-end latency additionally times Ultralytics predict() on a real 640-px test image
(pre-processing + network + NMS), median of 200 calls after warm-up.
Peak memory: torch.cuda.max_memory_allocated during the timed batch-1 forward passes.
Throughput: images/s at batch 32 (median of 50 passes after 10 warm-up), FP32.

Usage: python src/cost.py --tag full --models yolo11n yolo11s --domain taco
"""
import argparse
import glob
import os
import platform
import statistics
import time

import torch

from resultsio import update_results

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WARMUP, RUNS = 50, 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--models", nargs="+", default=["yolo11n", "yolo11s"])
    ap.add_argument("--domain", default="taco")
    a = ap.parse_args()
    from ultralytics import YOLO
    import copy
    import thop
    dev = torch.device("cuda")
    out = {"hardware": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                        "cuda": torch.version.cuda, "python": platform.python_version(),
                        "cpu": platform.processor()},
           "protocol": {"batch": 1, "imgsz": 640, "precision": "fp32", "warmup": WARMUP, "runs": RUNS}}
    data_dir = os.path.join(ROOT, "data", "yolo_smoke" if a.tag == "smoke" else "yolo", a.domain, "images", "test")
    img = sorted(glob.glob(os.path.join(data_dir, "*.jpg")))[0]
    for m in a.models:
        w = os.path.join(ROOT, "runs", a.tag, f"{m}_{a.domain}", "weights", "best.pt")
        yolo = YOLO(w)
        net = yolo.model.eval().float()
        params = sum(p.numel() for p in net.parameters())
        # GFLOPs reported as 2 x MACs (Ultralytics convention), unfused model at 640x640.
        macs, _ = thop.profile(copy.deepcopy(net), inputs=[torch.zeros(1, 3, 640, 640)], verbose=False)
        gflops = 2 * macs / 1e9
        yolo.fuse()  # Conv+BN fusion, as deployed
        net = yolo.model.to(dev).eval().float()
        x = torch.rand(1, 3, 640, 640, device=dev)
        with torch.inference_mode():
            for _ in range(WARMUP):
                net(x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ts = []
            for _ in range(RUNS):
                t0 = time.perf_counter()
                net(x)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000)
            peak = torch.cuda.max_memory_allocated() / 2 ** 20
            # Throughput at batch 32 (compute-bound; batch-1 latency on a desktop GPU is launch-bound).
            xb = torch.rand(32, 3, 640, 640, device=dev)
            for _ in range(10):
                net(xb)
            torch.cuda.synchronize()
            tb = []
            for _ in range(50):
                t0 = time.perf_counter()
                net(xb)
                torch.cuda.synchronize()
                tb.append(time.perf_counter() - t0)
            ips = 32 / statistics.median(tb)
        for _ in range(WARMUP):
            yolo.predict(img, imgsz=640, conf=0.25, verbose=False)
        e2e = []
        for _ in range(RUNS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            yolo.predict(img, imgsz=640, conf=0.25, verbose=False)
            torch.cuda.synchronize()
            e2e.append((time.perf_counter() - t0) * 1000)
        out[m] = {"params_m": params / 1e6, "gflops": gflops, "latency_ms": statistics.median(ts),
                  "latency_e2e_ms": statistics.median(e2e), "peak_mem_mb": peak,
                  "throughput_b32_ips": ips}
        print(m, out[m], flush=True)
        del yolo, net
        torch.cuda.empty_cache()
    update_results(a.tag, {"cost": out})


if __name__ == "__main__":
    main()
