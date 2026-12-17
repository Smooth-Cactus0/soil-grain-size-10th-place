"""Build ext_manifest.csv + ext_curves.json from public external datasets (runs on hades).

SandSnap (USACE, Zenodo 7063226, CC BY 4.0): beach-sand photo tiles, each with a
measured mm/px and sieved percentiles d10..d90. Used only to teach the
pixel-domain head what sand grains of a given pixel size look like.

usage: python prep_ext.py --ext /home/alexy/work/soilgsd/ext
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import norm

PCT = [10, 16, 25, 50, 65, 75, 84, 90]


def percentile_curve(dvals):
    """Sieve percentiles (mm) -> full curve with log-normal tails beyond d10 / d90."""
    x = np.log10(np.asarray(dvals, float))
    z = norm.ppf(np.array(PCT) / 100.0)
    lo = np.polyfit(z[:3], x[:3], 1)   # x as a function of z in the fine tail
    hi = np.polyfit(z[-3:], x[-3:], 1)
    lo[0], hi[0] = max(lo[0], 0.02), max(hi[0], 0.02)
    zl, zh = norm.ppf([0.001, 0.01, 0.05]), norm.ppf([0.95, 0.99, 0.999])
    xl = x[0] + lo[0] * (zl - z[0])
    xh = x[-1] + hi[0] * (zh - z[-1])
    xs = np.concatenate([[xl[0] - 0.05], xl, x, xh, [xh[-1] + 0.05]])
    fs = np.concatenate([[0.0], [0.1, 1, 5], PCT, [95, 99, 99.9], [100.0]])
    order = np.argsort(xs)
    xs, fs = np.maximum.accumulate(xs[order]), fs[order]
    return dict(d=(10 ** xs).tolist(), f=fs.tolist())


def sandsnap(root):
    d = root / "sandsnap"
    csv = next(d.glob("*usace*.csv"))
    df = pd.read_csv(csv)
    df["site"] = df.files.str.split("/").str[1]
    df["base"] = df.files.str.split("/").str[-1]
    # one consistent label per file only; drop pre-flipped copies (we flip online)
    ok = df.groupby("files").agg(n=("mm_px", "nunique"), m=("d50", "nunique"))
    df = df[df.files.map((ok.n == 1) & (ok.m == 1))].drop_duplicates("files")
    df = df[~df.base.str.endswith("cf.jpg")]
    on_disk = {}
    for p in d.rglob("*.jpg"):
        on_disk.setdefault(p.name, []).append(p)
    rows, curves = [], {}
    miss = 0
    for r in df.itertuples():
        cands = on_disk.get(r.base, [])
        hit = [p for p in cands if r.site in p.parts] or (cands if len(cands) == 1 else [])
        if not hit or not np.isfinite(r.mm_px) or r.mm_px <= 0:
            miss += 1
            continue
        img = cv2.imread(str(hit[0]), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        if img is None:
            miss += 1
            continue
        h, w = img.shape[0] * 8, img.shape[1] * 8
        if min(h, w) < 400:
            continue
        dv = [getattr(r, f"d{p}") for p in PCT]
        if not np.all(np.isfinite(dv)) or np.any(np.diff(dv) < 0):
            continue
        soil = f"ss_{r.site}_{int(r.pop)}_{r.d50:.4f}_{r.d90:.4f}"
        curves.setdefault(soil, percentile_curve(dv))
        rows.append(dict(source="sandsnap", soil=soil, level="one", path=str(hit[0].relative_to(root)),
                         ppm=round(1.0 / r.mm_px, 3), w=w, h=h))
    print(f"sandsnap: {len(rows)} photos, {len(curves)} soils, {miss} csv rows without a usable file")
    return rows, curves


PG_PPM0, PG_HI, PG_LO = 25.4, 0.75, 0.25


def photogranulometry(root):
    """Photogranulometry v1.0 (Plante St-Cyr et al. 2025, CC BY 4.0): files made by pg_fetch.py."""
    d = root / "pg"
    sieve = pd.read_csv(d / "meta" / "psd_mass_path_80_to_0_08mm_no_ballast.csv", dtype={"sample_id": str})
    hydro = pd.read_csv(d / "meta" / "psd_mass_path_80_to_0_0018mm.csv", dtype={"sample_id": str})
    curves = {}
    for tab in (sieve, hydro):  # hydro (more points) overrides where available
        cols = [c for c in tab.columns if c.startswith("%_") and c.endswith("mm")]
        dia = np.array([float(c[2:-2]) for c in cols])
        for sid, g in tab.groupby("sample_id"):
            v = g[cols].iloc[0].to_numpy(float)
            ok = np.isfinite(v)
            o = np.argsort(dia[ok])
            dd, ff = dia[ok][o], np.clip(np.maximum.accumulate(v[ok][o]), 0, 100)
            if len(dd) >= 8:
                curves[f"pg_{int(sid):04d}"] = dict(d=dd.tolist(), f=ff.tolist())
    rows = []
    for j in sorted((d / "done").glob("*.json")):
        m = json.load(open(j))
        stem = m["name"][:-4]
        soil = f"pg_{stem[:4]}"
        if soil not in curves:
            continue
        lo = d / "lo" / f"{stem}.jpg"
        if lo.exists():
            rows.append(dict(source="pg", soil=soil, level="lo", path=str(lo.relative_to(root)),
                             ppm=PG_PPM0 * PG_LO, w=m["lo"][1], h=m["lo"][0]))
        for t in range(m["tiles"]):
            rows.append(dict(source="pg", soil=soil, level="hi", path=f"pg/hi/{stem}_t{t:02d}.jpg",
                             ppm=PG_PPM0 * PG_HI, w=1024, h=1024))
    used = {r["soil"] for r in rows}
    f0 = np.array([curves[s]["f"][0] for s in used])
    print(f"pg: {len(rows)} files, {len(used)} soils; fines<{'0.08'}mm median {np.median(f0):.1f}%, "
          f"with hydrometer {sum(curves[s]['d'][0] < 0.05 for s in used)}")
    return rows, {s: curves[s] for s in used}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    root = Path(a.ext)
    rows, curves = [], {}
    for fn, sub in ((sandsnap, "sandsnap"), (photogranulometry, "pg")):
        if (root / sub).exists():
            r, c = fn(root)
            rows += r
            curves.update(c)
    man = pd.DataFrame(rows)
    man.to_csv(root / "ext_manifest.csv", index=False)
    json.dump(curves, open(root / "ext_curves.json", "w"))
    print(man.groupby(["source", "level"]).agg(n=("path", "size"), soils=("soil", "nunique"), ppm_med=("ppm", "median"),
                                               ppm_min=("ppm", "min"), ppm_max=("ppm", "max"), w=("w", "median")))


if __name__ == "__main__":
    main()
