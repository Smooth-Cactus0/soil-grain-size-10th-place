"""Turn per-view network outputs into 11-point curves; score CV, external OOF and the public-3.

usage: python fuse.py <preds_dir> [<preds_dir2> ...] [--write "variant;variant" --name v1 --outdir DIR]
       (each preds_dir holds preds_fold*.npy from train.py; several dirs = ensemble)

Read-outs of the same network:
  B  = mm-domain head at train-like scale (views <= 5.8 px/mm)             "matched"
  A  = pixel-domain head fused over all zooms incl. native resolution       "zoom"
  A tele = same head, zoom levels chained from wide to close-up             "telescoping"
Validation, in order of trust:
  1. out-of-fold external soils (Photogranulometry / SandSnap): hundreds of soils, never seen
     by the fold's model -> used to choose settings;
  2. held-out competition training soils;
  3. the three public test soils, scored locally against their known curves. That number
     equals what the public leaderboard returns for the same file, so it is feedback only
     (never a training label, never used to fit a parameter).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import COLS, DIAMS, LOGW, enforce_valid, load_sample_submission, load_train_labels  # noqa: E402

GP = 10 ** np.arange(-0.75, 3.001, 0.25)
GRID = 10 ** np.arange(-3.0, 2.51, 0.05)  # mm, dense axis for the telescoping fusion
PUBLIC = {
    "HPC_Airbus BS6-3": [0, 0, 0, 1.2797, 20.1097, 82.9982, 96.7093, 98.3548, 100, 100, 100],
    "HPC_Audorfring": [0, 0, 0, 20, 46, 77, 90, 92, 100, 100, 100],
    "HPC_Muenster_BS6_9_0-10m": [0, 0, 0, 0.19, 0.25, 0.73, 4.04, 15.04, 35.04, 87.04, 100],
}


def emd(a, b, known=None):
    w = LOGW if known is None else LOGW * known[:10]
    return float(np.abs(np.asarray(a, float)[:10] - np.asarray(b, float)[:10]) @ w) * (LOGW.sum() / max(w.sum(), 1e-9))


def trust(dpx, lo, hi, sig=0.3):
    """Weight of a view for pixel diameter dpx: 1 inside [lo, hi] px, log-gaussian shoulders."""
    l = np.log10(dpx)
    under = np.maximum(0, np.log10(lo) - l)
    over = np.maximum(0, l - np.log10(hi))
    return np.exp(-(under ** 2 + over ** 2) / (2 * sig ** 2)) + 1e-9


def head_b(views, pmax=5.8):
    v = [x for x in views if x["p"] <= pmax] or [min(views, key=lambda x: x["p"])]
    return np.mean([x["b_mean"] for x in v], 0) * 100


def head_a(views, lo=1.5, hi=40.0, pmax=1e9, pmin=0.0, shift=0.0):
    """Fuse the pixel-domain CDFs of all views onto the 11 mm support points.

    shift (decades): read the curve at d * 10**shift, i.e. treat grains as looking
    10**shift times larger in the photo than their sieve size."""
    v = [x for x in views if pmin <= x["p"] <= pmax] or views
    num, den = np.zeros(11), np.zeros(11)
    for x in v:
        dpx = DIAMS * 10 ** shift * x["p"]
        f = np.interp(np.log10(dpx), np.log10(GP), x["a_mean"], left=np.nan, right=1.0)
        f = np.where(np.isnan(f), x["a_mean"][0], f)  # below the grid: an upper bound only
        w = trust(dpx, lo, hi)
        num += w * f
        den += w
    return num / den * 100, max(x["p"] for x in v)


def head_a_tele(views, lo=1.5, hi=40.0, pmax=1e9, pmin=0.0, shift=0.0):
    """Telescoping fusion: coarse views set how much mass is finer than a hand-off diameter,
    finer views only supply the SHAPE of the curve below it.

    Why: a native-resolution crop that lands on the face of a stone sees fine texture
    and cannot know it is looking at a stone. The wide view knows. So each zoom level is
    trusted only for the relative distribution inside its resolvable band, and the
    levels are chained from wide to close-up by multiplication at the hand-off points.
    """
    v = [x for x in views if pmin <= x["p"] <= pmax] or views
    byp = {}
    for x in v:  # average photos / folds that share a zoom level
        byp.setdefault(round(np.log10(x["p"]) / 0.05), []).append(x)
    levels = sorted(((np.mean([x["p"] for x in g]), np.mean([x["a_mean"] for x in g], 0)) for g in byp.values()))
    lg = np.log10(GRID)

    def curve(p, a):
        f = np.interp(lg + np.log10(p), np.log10(GP), a, left=np.nan, right=1.0)
        return np.where(np.isnan(f), a[0], f)

    p0, a0 = levels[0]
    Fc = curve(p0, a0)
    for p, a in levels[1:]:
        f = curve(p, a)
        k = int(np.argmin(np.abs(GRID - hi / p)))  # top of this level's trusted band
        scale = Fc[k] / max(f[k], 1e-4)
        below = np.arange(len(GRID)) < k
        Fc = np.where(below, np.minimum(f * scale, Fc[k]), Fc)
    out = np.interp(np.log10(DIAMS) + shift, lg, Fc) * 100
    return out, levels[-1][0]


def combine(views, mode, **kw):
    b = head_b(views)
    if mode == "B":
        return enforce_valid(b)
    sel = {k: v for k, v in kw.items() if k in ("lo", "hi", "pmax", "pmin", "shift")}
    if kw.get("auto"):
        # sandy soils: zoom fusion; gravelly soils (zoom says < auto % finer than 2 mm): telescoping,
        # because close-ups of stone faces would otherwise be read as fine matrix
        a, pmax = head_a(views, **sel)
        if a[6] < kw["auto"]:
            a, pmax = head_a_tele(views, hi=kw.get("tele_hi", 20.0), shift=kw.get("shift", 0.0))
    else:
        a, pmax = (head_a_tele if kw.get("tele") else head_a)(views, **sel)
    # sub-resolution support points (< ~0.4 px in the sharpest view): the pixel head cannot see
    # them, so scale head B's shape below the finest resolved point
    res = DIAMS * pmax >= kw.get("res_px", 0.4)
    j = int(np.argmax(res))
    out = a.copy()
    if j > 0:
        ratio = np.clip(b[:j] / max(b[j], 1e-6), 0, 1)
        out[:j] = a[j] * ratio
    # clean sand: once (almost) everything passes 6.3 mm, nothing is retained on 20 mm either.
    # The residual 0.5-1.5 % comes from wide views that cannot resolve sand and guess a coarse tail.
    if kw.get("snap") and out[7] >= kw["snap"]:
        out[8:] = 100.0
    if mode == "A":
        return enforce_valid(out)
    if mode == "AB":
        return enforce_valid(0.5 * out + 0.5 * b)
    raise ValueError(mode)


VARIANTS = {
    "B matched": dict(mode="B"),
    "A zoom": dict(mode="A", lo=1.5, hi=40),
    "A zoom s.05": dict(mode="A", lo=1.5, hi=40, shift=0.05),
    "A zoom s.10": dict(mode="A", lo=1.5, hi=40, shift=0.10),
    "A matched-only": dict(mode="A", lo=1.5, hi=40, pmax=5.8),
    "A tele40": dict(mode="A", tele=True, hi=40),
    "A tele40 s.05": dict(mode="A", tele=True, hi=40, shift=0.05),
    "A tele10": dict(mode="A", tele=True, hi=10),
    "AB blend": dict(mode="AB", lo=1.5, hi=40),
    # the two final read-outs (settings chosen on out-of-fold external soils, see README)
    "V1 zoom": dict(mode="A", lo=4.0, hi=40),
    "V2 auto shift": dict(mode="A", lo=4.0, hi=40, auto=80, tele_hi=20, shift=0.04),
    # second round: identical sand read-out in both files (mid shift, tail snap); the two files
    # differ only in how gravelly soils are read (zoom = calibrated in-domain, tele = robust
    # when close-ups read finer than wide views)
    "F1 zoom": dict(mode="A", lo=4.0, hi=40, shift=0.02, snap=97),
    "F2 auto": dict(mode="A", lo=4.0, hi=40, auto=80, tele_hi=20, shift=0.02, snap=97),
}


def load(dirs):
    """-> (train, test, ext) dicts sample_id -> list of view records; ext truth/known/class."""
    recs, ec = [], {}
    for d in dirs:
        for f in sorted(Path(d).glob("preds_fold*.npy")):
            recs += list(np.load(f, allow_pickle=True))
        if (Path(d) / "ext_curves.json").exists():
            ec.update(json.load(open(Path(d) / "ext_curves.json")))
    tr, te, ex = {}, {}, {}
    for r in recs:
        {"train": tr, "test": te}.get(r["split"], ex).setdefault(r["sample_id"], []).append(r)
    truth, known, cls = {}, {}, {}
    q = np.log10(DIAMS)
    for s in list(ex):
        if s not in ec:
            del ex[s]
            continue
        x, f = np.log10(np.array(ec[s]["d"])), np.array(ec[s]["f"])
        t = np.interp(q, x, f, right=100.0)
        below = q < x[0]
        t[below] = f[0] * np.clip(1 - (x[0] - q[below]), 0, 1)
        truth[s], known[s] = t, ~(below & (f[0] > 5))
        cls[s] = ("beach" if s.startswith("ss_") else "sand" if (t[3] < 12 and t[6] > 80) else
                  "fine" if t[3] >= 35 else "gravel" if t[6] < 45 else "mixed")
    return tr, te, ex, truth, known, cls


def ext_table(ex, truth, known, cls, variants):
    rows = {n: {s: emd(combine(v, **kw), truth[s], known[s]) for s, v in ex.items()} for n, kw in variants.items()}
    df = pd.DataFrame(rows)
    df["cls"] = pd.Series(cls)
    return pd.concat([df.groupby("cls").mean(numeric_only=True), df.mean(numeric_only=True).to_frame("ALL").T])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--write", default="", help="semicolon list of variant names to write as submissions")
    ap.add_argument("--name", default="v")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--keep_fines", action="store_true",
                    help="keep predicted sub-0.063 mm points on test (default: set to 0, see README)")
    ap.add_argument("--per_soil", action="store_true")
    a = ap.parse_args()
    tr, te, ex, truth, known, cls = load(a.preds)
    labels = load_train_labels()
    print(f"train soils {len(tr)}; test soils {len(te)}; external out-of-fold soils {len(ex)}")
    pd.set_option("display.width", 250)

    if ex:
        print("\n=== out-of-fold external soils, EMD on lab-measured points ===")
        print(ext_table(ex, truth, known, cls, VARIANTS).round(2).to_string())
        print(pd.Series(cls).value_counts().to_dict())
        for c in ("sand", "beach"):
            ss = [s for s in ex if cls[s] == c]
            if ss:
                bias = np.mean([combine(ex[s], **VARIANTS["A zoom"]) - truth[s] for s in ss], 0)
                print(f"signed bias of 'A zoom' on {c} (n={len(ss)}), points 0.063..6.3 mm: {np.round(bias[3:8], 1).tolist()}")
    if tr:
        df = pd.DataFrame({n: {s: emd(combine(v, **kw), labels.loc[s].to_numpy(float)) for s, v in tr.items()}
                           for n, kw in VARIANTS.items()}).sort_index()
        print("\n=== held-out competition training soils (EMD) ===")
        if a.per_soil:
            print(df.round(1).to_string())
        coarse = [s for s in df.index if labels.loc[s, "0.063"] < 25]
        print(pd.DataFrame({"mean all 24": df.mean(), "median": df.median(),
                            f"mean non-fine ({len(coarse)})": df.loc[coarse].mean()}).T.round(2).to_string())
    if te:
        print("\n=== public-3 feedback (EMD vs known public curves; fines zeroed unless --keep_fines) ===")
        preds = {}
        for name, kw in VARIANTS.items():
            p = {s: combine(v, **kw) for s, v in te.items()}
            if not a.keep_fines:
                for s in p:
                    p[s][:3] = 0.0
            preds[name] = p
            e = [emd(p[s], t) for s, t in PUBLIC.items()]
            print(f"{name:16s} BS6-3 {e[0]:6.2f}  Audorfring {e[1]:6.2f}  Muenster {e[2]:6.2f}  mean {np.mean(e):6.2f}")
        order = list(load_sample_submission().index)
        show = [n for n in a.write.split(";") if n] or ["A zoom", "A tele40"]
        for name in show:
            print(f"\n--- test curves, {name} ---")
            for s in order:
                print(f"{s:28s}", np.round(preds[name][s], 1).tolist())
        for name in [n for n in a.write.split(";") if n]:
            df = pd.DataFrame({s: preds[name][s] for s in order}, index=COLS).T
            df.index.name = "sample_id"
            arr = df.to_numpy(float)
            assert (np.diff(arr, axis=1) >= -1e-9).all() and np.allclose(arr[:, -1], 100)
            out = Path(a.outdir) / f"honest_{a.name}_{name.replace(' ', '_').replace('.', '')}.csv"
            df.round(4).to_csv(out)
            print("wrote", out)


if __name__ == "__main__":
    main()
