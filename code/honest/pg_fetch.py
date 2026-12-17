"""Fetch + shrink a subset of the public Photogranulometry v1.0 dataset (runs on hades).

Plante St-Cyr et al. 2025, DOI 10.20383/103.01316, CC BY 4.0: 321 Montreal soils,
45 MP tray photos at a fixed scale, lab sieve curves (80 mm .. 0.08 mm, some with
hydrometer). Files are public over HTTPS. Each 35 MB photo is downloaded, cut to
the soil area, stored as 1024 px tiles at HI px/mm plus one low-res overview,
and the original is deleted.

usage:
  python pg_fetch.py --root EXT/pg --probe 0078_bulk_moist_tray016_10.jpg ...
  python pg_fetch.py --root EXT/pg --per_state 1 [--workers 6]
"""
import argparse
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(2)
BASE = "https://g-772fa5.cd4fe.0ec8.data.globus.org/1/published/publication_1311/submitted_data/images_soil/"
PPM0 = 25.4          # native px/mm (39.4 um/px, fixed rig)
HI, LO = 0.75, 0.25  # stored scales -> 19.05 and 6.35 px/mm
NAME = re.compile(r"^(\d{4})_([a-z]+)_(dry|moist)_tray(\d+)_(\d+)\.jpg$")


def soil_rect(bgr):
    """Bounding box of the soil inside the tray (tray rim / table trimmed).

    Works on a 1/16 thumbnail: the soil is the large textured region; rows and
    columns are trimmed from each side until they are mostly 'soil-like'
    (local standard deviation above a threshold relative to the centre).
    """
    k = 16
    g = cv2.cvtColor(cv2.resize(bgr, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu = cv2.blur(g, (9, 9))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - mu * mu, 0))
    h, w = g.shape
    c = sd[h // 3: 2 * h // 3, w // 3: 2 * w // 3]
    thr = 0.35 * np.median(c)
    m = (sd > thr).astype(np.float32)
    rows, cols = m.mean(1), m.mean(0)

    def first(p):
        idx = np.where(p > 0.8)[0]
        return int(idx[0]) if len(idx) else 0

    y0, y1 = first(rows), h - first(rows[::-1])
    x0, x1 = first(cols), w - first(cols[::-1])
    mx, my = int(0.02 * w), int(0.02 * h)
    x0, x1, y0, y1 = x0 + mx, x1 - mx, y0 + my, y1 - my
    if x1 - x0 < 0.4 * w or y1 - y0 < 0.4 * h:  # detection failed: central 70%
        x0, x1, y0, y1 = int(0.15 * w), int(0.85 * w), int(0.15 * h), int(0.85 * h)
    return x0 * k, y0 * k, x1 * k, y1 * k


def fetch(name, tmp):
    out = tmp / name
    for attempt in range(6):
        r = subprocess.run(["wget", "-q", "-c", "--tries=3", "--timeout=60", "-O", str(out), BASE + name])
        if r.returncode == 0 and out.stat().st_size > 1e6:
            return out
        time.sleep(5 + 5 * attempt)
    return None


def process(name, root, keep_debug=False):
    stem = name[:-4]
    done = root / "done" / (stem + ".json")
    if done.exists():
        return "skip"
    src = fetch(name, root / "tmp")
    if src is None:
        return "FAILED download"
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        return "FAILED decode"
    x0, y0, x1, y1 = soil_rect(img)
    soil = img[y0:y1, x0:x1]
    hi = cv2.resize(soil, None, fx=HI, fy=HI, interpolation=cv2.INTER_AREA)
    lo = cv2.resize(soil, None, fx=LO, fy=LO, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(root / "lo" / (stem + ".jpg")), lo, [cv2.IMWRITE_JPEG_QUALITY, 92])
    T, n = 1024, 0
    H, W = hi.shape[:2]
    ys = np.linspace(0, H - T, max(1, H // T)).astype(int) if H >= T else []
    xs = np.linspace(0, W - T, max(1, W // T)).astype(int) if W >= T else []
    for y in ys:
        for x in xs:
            cv2.imwrite(str(root / "hi" / f"{stem}_t{n:02d}.jpg"), hi[y:y + T, x:x + T], [cv2.IMWRITE_JPEG_QUALITY, 92])
            n += 1
    if keep_debug:
        t = cv2.resize(img, None, fx=1 / 6, fy=1 / 6, interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (x0 // 6, y0 // 6), (x1 // 6, y1 // 6), (0, 0, 255), 4)
        cv2.imwrite(str(root / "debug" / (stem + "_thumb.jpg")), t, [cv2.IMWRITE_JPEG_QUALITY, 80])
        cy, cx = img.shape[0] // 2, img.shape[1] // 2
        cv2.imwrite(str(root / "debug" / (stem + "_native.jpg")), img[cy - 400:cy + 400, cx - 400:cx + 400], [cv2.IMWRITE_JPEG_QUALITY, 92])
    json.dump(dict(name=name, rect=[x0, y0, x1, y1], shape=list(img.shape[:2]), tiles=n, lo=list(lo.shape[:2])), open(done, "w"))
    src.unlink()
    return f"ok tiles={n}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--probe", nargs="*", default=None)
    ap.add_argument("--per_state", type=int, default=1, help="photos per (sample, moisture state), spread over trays")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    for d in ("tmp", "hi", "lo", "done", "debug"):
        (root / d).mkdir(parents=True, exist_ok=True)
    if a.probe is not None:
        for n in a.probe:
            print(n, process(n, root, keep_debug=True), flush=True)
        return
    listing = json.load(open(root / "meta" / "fs_images_soil.json"))["contents"]
    labelled = set(pd.read_csv(root / "meta" / "psd_mass_path_80_to_0_08mm_no_ballast.csv").image_path.str.split("/").str[-1])
    groups = {}
    for f in listing:
        m = NAME.match(f["name"])
        if m and f["name"] in labelled:
            groups.setdefault((m.group(1), m.group(3)), []).append((m.group(4), m.group(5), f["name"]))
    todo = []
    for key, items in sorted(groups.items()):
        trays = {}
        for tray, idx, name in sorted(items):
            trays.setdefault(tray, []).append(name)
        order = []  # round-robin over trays so extra photos come from different sub-samples
        for i in range(max(len(v) for v in trays.values())):
            order += [v[i] for v in trays.values() if i < len(v)]
        todo += order[: a.per_state]
    print(f"{len(groups)} (sample, state) groups -> {len(todo)} photos", flush=True)
    t0, n = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        for name, res in zip(todo, ex.map(lambda nm: process(nm, root), todo)):
            n += 1
            if res != "skip" and (n % 10 == 0 or res.startswith("FAILED")):
                print(f"{n}/{len(todo)} {name} {res} ({time.time() - t0:.0f}s)", flush=True)
    print("PG_FETCH_DONE", flush=True)


if __name__ == "__main__":
    main()
