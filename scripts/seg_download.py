"""Segmented parallel HTTP download with resume (one part file per segment).

Usage: python scripts/seg_download.py URL OUT [N_SEGMENTS]
"""
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CHUNK = 1 << 20


def total_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def fetch(url, start, end, part):
    for attempt in range(50):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if start + have > end:
            return
        req = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab") as f:
                if r.status != 206:
                    raise RuntimeError(f"status {r.status}")
                while True:
                    b = r.read(CHUNK)
                    if not b:
                        break
                    f.write(b)
        except Exception as e:
            print(f"{part}: retry {attempt} after {e}", flush=True)
            time.sleep(5)
    raise RuntimeError(f"{part} failed")


def main():
    url, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    size = total_size(url)
    step = size // n + 1
    ranges = [(i * step, min(size - 1, (i + 1) * step - 1), f"{out}.part{i:02d}") for i in range(n)]
    t0 = time.time()
    with ThreadPoolExecutor(n) as ex:
        list(ex.map(lambda r: fetch(url, *r), ranges))
    with open(out, "wb") as f:
        for _, _, part in ranges:
            with open(part, "rb") as p:
                while b := p.read(64 * CHUNK):
                    f.write(b)
    assert os.path.getsize(out) == size, "size mismatch"
    for _, _, part in ranges:
        os.remove(part)
    print(f"done {size} bytes in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
