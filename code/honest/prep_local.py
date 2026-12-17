"""Stage the data for the honest image-only model (runs on the laptop).

Builds staging/ with ASCII-named photo copies, a manifest (sample, camera,
effective px/mm, soil rectangle) and the full training sieve curves. Uses ONLY
the competition photos + the hosts' public Zenodo sieve curves for the 24
training soils. No GRAI3 model output, no digitised figures, no probed values.

usage: python prep_local.py <staging_dir>
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import COLS, DIAMS, ROOT, eff_ppm, load_train_labels, photo_index  # noqa: E402

STAGE = Path(sys.argv[1])
(STAGE / "photos").mkdir(parents=True, exist_ok=True)


def imread(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def soil_rect(bgr):
    """Largest central rectangle free of the black tray rim.

    Per side: within the outer 30% of the image find the innermost row/column
    that is mostly tray-black, cut just inside it. Returns x0, y0, x1, y1 in
    full-resolution pixels.
    """
    H, W = bgr.shape[:2]
    k = max(H, W) / 400.0
    small = cv2.resize(bgr, (int(W / k), int(H / k)), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    dark = (g < 45).astype(np.float32)
    h, w = g.shape

    def cut(profile, n):
        lim = int(0.30 * n)
        idx = np.where(profile[:lim] > 0.35)[0]
        return (idx.max() + 1 + 0.025 * n) if len(idx) else 0.015 * n

    rows, cols = dark.mean(1), dark.mean(0)
    y0 = cut(rows, h); y1 = h - cut(rows[::-1], h)
    x0 = cut(cols, w); x1 = w - cut(cols[::-1], w)
    return [int(round(v * k)) for v in (x0, y0, x1, y1)]


ph = photo_index()
ph = ph[ph.ok].reset_index(drop=True)
rows, thumbs = [], []
for i, r in ph.iterrows():
    src = Path(r["path"])
    img = imread(src)
    H, W = img.shape[:2]
    x0, y0, x1, y1 = soil_rect(img)
    fid = f"{'tr' if r['split'] == 'train' else 'te'}{i:04d}{src.suffix.lower()}"
    shutil.copyfile(src, STAGE / "photos" / fid)
    rows.append(dict(fid=fid, split=r["split"], sample_id=r["sample_id"], camera=r["camera"],
                     w=W, h=H, ppm=round(eff_ppm(r["camera"], W, H), 4),
                     x0=x0, y0=y0, x1=x1, y1=y1, src=src.name))
    # thumbnail with the rectangle, for a visual check
    k = 300.0 / max(H, W)
    t = cv2.resize(img, (int(W * k), int(H * k)), interpolation=cv2.INTER_AREA)
    cv2.rectangle(t, (int(x0 * k), int(y0 * k)), (int(x1 * k), int(y1 * k)), (0, 0, 255), 2)
    if t.shape[0] > t.shape[1]:
        t = cv2.rotate(t, cv2.ROTATE_90_CLOCKWISE)
    canvas = np.zeros((230, 300, 3), np.uint8)
    canvas[: t.shape[0], : t.shape[1]] = t[:230, :300]
    cv2.putText(canvas, f"{r['sample_id'][-14:]} {fid[:6]}", (4, 224), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    thumbs.append(canvas)

man = pd.DataFrame(rows)
man.to_csv(STAGE / "manifest.csv", index=False)
man["rw_mm"] = (man.x1 - man.x0) / man.ppm
man["rh_mm"] = (man.y1 - man.y0) / man.ppm
print(man.groupby(["split", "camera"]).agg(n=("fid", "size"), ppm=("ppm", "mean"),
                                           rw=("rw_mm", "mean"), rh=("rh_mm", "mean"),
                                           rmin=("rh_mm", "min")).round(2))

for s in range(0, len(thumbs), 42):
    chunk = thumbs[s:s + 42]
    while len(chunk) % 6:
        chunk.append(np.zeros_like(chunk[0]))
    sheet = np.vstack([np.hstack(chunk[j:j + 6]) for j in range(0, len(chunk), 6)])
    cv2.imwrite(str(STAGE / f"rects_{s // 42}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])

# full sieve curves: Zenodo points merged with the competition's 11 support points
labels = load_train_labels()
curves = {}
for sid in labels.index:
    pts = {float(d): float(v) for d, v in zip(DIAMS, labels.loc[sid, COLS].to_numpy(float))}
    f = ROOT / "external" / f"{sid}.csv"
    if f.exists():
        z = pd.read_csv(f).dropna()
        for d, v in zip(z.diam, z.finer):
            pts.setdefault(float(d), float(v))
    d = np.array(sorted(pts)); v = np.maximum.accumulate(np.array([pts[x] for x in d]))
    curves[sid] = dict(d=d.tolist(), f=np.clip(v, 0, 100).tolist())
json.dump(curves, open(STAGE / "curves.json", "w"))
labels.to_csv(STAGE / "labels11.csv")
print("soils:", len(curves), "photos:", len(man), "->", STAGE)
