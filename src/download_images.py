"""Parallel image fetch for COCO files that store a flickr_url per image (TACO, UAVVaste).

Missing images are tolerated and logged to <out>/download_report.json.
Usage: python src/download_images.py ANNOTATIONS.json OUT_DIR [WORKERS] [--prefer-640]
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def fetch(img, out_dir):
    dest = os.path.join(out_dir, img["file_name"])
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return img["id"], True, "cached"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    # Flickr rate-limits original-size (_o) fetches hard; the 640px rendition is not limited
    # and matches the 640px training resolution. prepare_data.py rescales boxes to actual size.
    url = (PREFER_640 and img.get("flickr_640_url")) or img.get("flickr_url")
    if not url:
        return img["id"], False, "no url"
    err = ""
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) < 1000:
                raise RuntimeError(f"tiny response {len(data)} bytes")
            with open(dest + ".tmp", "wb") as f:
                f.write(data)
            os.replace(dest + ".tmp", dest)
            return img["id"], True, "ok"
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}"
            if e.code == 404 or e.code == 410:
                break
            wait = int(e.headers.get("Retry-After") or 0) if e.code == 429 else 0
            time.sleep(max(wait, 15 * (attempt + 1)) if e.code == 429 else 3 * (attempt + 1))
        except Exception as e:
            err = str(e)
            time.sleep(3 * (attempt + 1))
    return img["id"], False, err


PREFER_640 = "--prefer-640" in sys.argv


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ann, out_dir = args[0], args[1]
    workers = int(args[2]) if len(args) > 2 else 32
    images = json.load(open(ann))["images"]
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda im: fetch(im, out_dir), images))
    missing = [{"id": i, "error": e} for i, ok, e in res if not ok]
    report = {"total": len(images), "downloaded": len(images) - len(missing),
              "missing": len(missing), "missing_detail": missing, "seconds": round(time.time() - t0)}
    json.dump(report, open(os.path.join(out_dir, "download_report.json"), "w"), indent=1)
    print({k: v for k, v in report.items() if k != "missing_detail"}, flush=True)


if __name__ == "__main__":
    main()
