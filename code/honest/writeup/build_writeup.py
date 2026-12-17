"""Build the solution write-up page (index.html + img/) from the saved fold predictions.

usage: python build_writeup.py <runs_dir> <out_dir>
       runs_dir holds cv1 .. cv4 (each with preds_fold*.npy, as exported by hades_export.sh)

Every number on the page that can be recomputed is recomputed here from the predictions;
leaderboard scores are the ones Kaggle returned (see EXPERIMENTS.md).
"""
import html
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE.parent))
import fuse  # noqa: E402
from common import DIAMS, TEST_PHOTOS  # noqa: E402

RUNS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
(OUT / "img").mkdir(parents=True, exist_ok=True)
V1, F1, F2 = fuse.VARIANTS["V1 zoom"], fuse.VARIANTS["F1 zoom"], fuse.VARIANTS["F2 auto"]
BS, AUD, MUE, LIDL = "HPC_Airbus BS6-3", "HPC_Audorfring", "HPC_Muenster_BS6_9_0-10m", "HPC_Testfeld Lidl WHV"
PRIVATE = {"v1 zoom": 11.35330, "v1 auto shift": 9.68266, "v2 zoom": 10.37657, "v2 auto": 9.55925, "api": 12.02815}
esc = html.escape


# ------------------------------------------------------------------ numbers
def test_pred(te, kw):
    out = {}
    for s, v in te.items():
        p = fuse.combine(v, **kw)
        p[:3] = 0.0
        out[s] = p
    return out


def d50(c, ok=None):
    c = np.asarray(c, float)
    if c[0] >= 50 or c[-1] < 50:
        return None
    j = int(np.argmax(c >= 50))
    if ok is not None and not (ok[j - 1] and ok[j]):
        return None
    lg = np.log10(DIAMS)
    t = 0.0 if c[j] == c[j - 1] else (50 - c[j - 1]) / (c[j] - c[j - 1])
    return 10 ** (lg[j - 1] + t * (lg[j] - lg[j - 1]))


def levels(views):
    by = {}
    for x in views:
        by.setdefault(round(x["p"], 1), []).append(x["a_mean"])
    return {p: np.mean(a, 0) for p, a in sorted(by.items(), reverse=True)}


def read_mm(a, p, d):
    return np.interp(np.log10(np.asarray(d, float) * p), np.log10(fuse.GP), a, left=a[0], right=1.0) * 100


print("loading predictions ...", flush=True)
tr, te, ex, truth, known, cls = fuse.load([RUNS / n for n in ("cv2", "cv3", "cv4")])
P1, P2 = test_pred(te, F1), test_pred(te, F2)
PUB = {s: np.array(t, float) for s, t in fuse.PUBLIC.items()}
pub_emd = {s: fuse.emd(P2[s], PUB[s]) for s in PUB}
order = [s for s in P1 if s not in PUB]
sands = [s for s in order if s != LIDL]

stages = []
for label, sub, names, kw in (
        ("Competition photos only", "24 soils, all at 4.6 px/mm", ["cv1"], V1),
        ("+ Montreal and beach soils", "1 photo per soil and moisture state", ["cv2"], V1),
        ("+ more photos, longer training", "3 photos per soil and moisture state", ["cv3"], V1),
        ("Both runs together", "12 models", ["cv2", "cv3"], V1),
        ("+ a larger-backbone run", "18 models", ["cv2", "cv3", "cv4"], V1),
        ("+ final read-out", "size shift and tail snap", ["cv2", "cv3", "cv4"], F1)):
    t_ = fuse.load([RUNS / n for n in names])[1]
    stages.append((label, sub, fuse.emd(test_pred(t_, kw)[BS], PUB[BS])))
    print(f"  {label:34s} BS6-3 {stages[-1][2]:6.2f}", flush=True)

oof = {}
for s, v in ex.items():
    p = fuse.combine(v, **F2)
    oof[s] = dict(p=p, e=fuse.emd(p, truth[s], known[s]), c=cls[s], dp=d50(p), dt=d50(truth[s], known[s]))
CLASSES = [("beach", "Beach sands (SandSnap)"), ("sand", "Sands (Montreal)"), ("mixed", "Mixed sand and gravel"),
           ("gravel", "Gravels"), ("fine", "Silts and clays")]
cstat = {c: (float(np.mean([o["e"] for o in oof.values() if o["c"] == c])),
             float(np.median([o["e"] for o in oof.values() if o["c"] == c])),
             sum(o["c"] == c for o in oof.values())) for c, _ in CLASSES}
for c, (m, md, n) in cstat.items():
    print(f"  OOF {c:7s} n={n:3d} mean {m:5.2f} median {md:5.2f}")
n_oof = len(oof)
lv = {s: levels(te[s]) for s in (BS, MUE, LIDL)}
f2mm = {s: [(p, float(read_mm(a, p, [2.0])[0])) for p, a in lv[s].items()] for s in lv}
lidl_gain = (PRIVATE["v2 zoom"] - PRIVATE["v2 auto"]) * 7
print("  public EMD", {k: round(v, 2) for k, v in pub_emd.items()}, "Lidl gain", round(lidl_gain, 2))
print("  Lidl F(2mm) by level", [(p, round(f, 1)) for p, f in f2mm[LIDL]])


# ------------------------------------------------------------------ photos
def photos():
    im = ImageOps.exif_transpose(Image.open(TEST_PHOTOS / "iPhone16_HPC_Airbus BS6-3 (2).JPG")).convert("RGB")
    c = im.crop((3150, 1000, 3150 + 420, 1000 + 420))
    c.save(OUT / "img" / "sand_native.jpg", quality=80)
    small = c.resize((round(420 * 4.6 / 19.52),) * 2, Image.LANCZOS)
    small.resize((420, 420), Image.NEAREST).save(OUT / "img" / "sand_train_res.jpg", quality=80)
    im = ImageOps.exif_transpose(Image.open(TEST_PHOTOS / "iPhone14_HPC_Testfeld Lidl WHV (1).JPG")).convert("RGB")
    cx, cy, h = 880, 1790, 128
    im.crop((cx - h, cy - h, cx + h, cy + h)).resize((384, 384), Image.LANCZOS).save(OUT / "img" / "stone_close.jpg", quality=82)
    wide = im.crop((0, 0, 2700, 3600)).resize((390, 520), Image.LANCZOS)
    k = 390 / 2700
    d = ImageDraw.Draw(wide)
    box = [(cx - h) * k, (cy - h) * k, (cx + h) * k, (cy + h) * k]
    d.rectangle([box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2], outline=(20, 30, 26), width=2)
    d.rectangle(box, outline=(255, 255, 255), width=2)
    wide.save(OUT / "img" / "stone_wide.jpg", quality=80)


photos()


# ------------------------------------------------------------------ svg helpers
def lx(d, d0, d1, x0, x1):
    return x0 + (math.log10(d) - math.log10(d0)) / (math.log10(d1) - math.log10(d0)) * (x1 - x0)


def T(x, y, s, c="", a="start", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{c}" text-anchor="{a}"{extra}>{esc(str(s))}</text>'


def LN(xa, ya, xb, yb, c):
    return f'<line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" class="{c}"/>'


def PL(pts, c):
    return f'<polyline class="{c}" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>'


MAJOR = [("Clay", 2e-4, 0.002), ("Silt", 0.002, 0.063), ("Sand", 0.063, 2.0), ("Gravel", 2.0, 63.0), ("Cobbles", 63.0, 630.0)]
MINOR = [(0.002, 0.0063, "fine"), (0.0063, 0.02, "medium"), (0.02, 0.063, "coarse"), (0.063, 0.2, "fine"),
         (0.2, 0.63, "medium"), (0.63, 2.0, "coarse"), (2.0, 6.3, "fine"), (6.3, 20.0, "medium"), (20.0, 63.0, "coarse")]


def band(d0, d1, x0, x1, top=6, short=False):
    """The fraction header of a lab grain-size sheet (ISO 14688 names), 34 px tall."""
    o = [f'<rect class="band" x="{x0}" y="{top}" width="{x1 - x0}" height="34"/>', LN(x0, top + 17, x1, top + 17, "bandrule")]
    for name, a, b in MAJOR:
        a2, b2 = max(a, d0), min(b, d1)
        if a2 >= b2:
            continue
        xa, xb = lx(a2, d0, d1, x0, x1), lx(b2, d0, d1, x0, x1)
        if xb - xa > len(name) * 7.8 + 8:
            o.append(T((xa + xb) / 2, top + 12.5, name.upper(), "bandmaj", "middle"))
        if a > d0:
            o.append(LN(xa, top, xa, top + 34, "bandrule"))
    for a, b, w in MINOR:
        a2, b2 = max(a, d0), min(b, d1)
        if a2 >= b2:
            continue
        xa, xb = lx(a2, d0, d1, x0, x1), lx(b2, d0, d1, x0, x1)
        o.append(T((xa + xb) / 2, top + 29, w[0] if short else w, "bandmin", "middle"))
        if a > d0:
            o.append(LN(xa, top + 17, xa, top + 34, "bandrule"))
    return o


def gsd(series, d0=0.02, d1=200.0, W=720, H=390, gap=None, big=None, xt=None, short=False, aria=""):
    """Cumulative grain-size chart drawn like a lab sheet. series: dicts(y, c, pts=True, thin=False)."""
    L, R, Tm, B = (38 if short else 50), 12, 46, (30 if short else 44)
    x0, x1, y0, y1 = L, W - R, Tm, H - B
    fx = lambda d: lx(d, d0, d1, x0, x1)  # noqa: E731
    fy = lambda f: y1 - f / 100 * (y1 - y0)  # noqa: E731
    idx = [i for i, d in enumerate(DIAMS) if d0 * 0.999 <= d <= d1 * 1.001]
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(aria)}">'] + band(d0, d1, x0, x1, short=short)
    for f in range(0, 101, 20):
        o.append(LN(x0, fy(f), x1, fy(f), "grid"))
        o.append(T(x0 - 7, fy(f) + 4, f, "", "end"))
    for i in idx:
        o.append(LN(fx(DIAMS[i]), y0, fx(DIAMS[i]), y1, "gridmaj" if DIAMS[i] in (0.063, 2.0, 63.0) else "grid"))
    for d in (xt or [DIAMS[i] for i in idx]):
        o.append(T(fx(d), y1 + 16, "%g" % d, "", "middle"))
    if not short:
        o.append(T((x0 + x1) / 2, y1 + 36, "grain diameter in mm (log scale)", "axt", "middle"))
        o.append(T(13, (y0 + y1) / 2, "% of mass finer", "axt", "middle", f' transform="rotate(-90 13 {(y0 + y1) / 2:.1f})"'))
    o.append(f'<rect class="frame" x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}"/>')
    if gap is not None:
        a, b = gap
        pts = [(fx(DIAMS[i]), fy(a[i])) for i in idx] + [(fx(DIAMS[i]), fy(b[i])) for i in reversed(idx)]
        o.append(f'<polygon class="gapfill" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')
    for s in series:
        pts = [(fx(DIAMS[i]), fy(s["y"][i])) for i in idx]
        o.append(PL(pts, f'ln {s["c"]}' + (" thin" if s.get("thin") else "")))
        if s.get("pts", True):
            o += [f'<circle class="pt {s["c"]}" cx="{x:.1f}" cy="{y:.1f}" r="{2.6 if s.get("thin") else 3.6}"/>' for x, y in pts]
    if big:
        o.append(T(x0 + 14, y0 + 38, big[0], "bigval"))
        o.append(T(x0 + 15, y0 + 56, big[1], "bigsub"))
    return "\n".join(o) + "</svg>"


def ruler():
    W, H, L, R = 1000, 234, 214, 14
    d0, d1, x0, x1 = 0.02, 200.0, L, W - R
    fx = lambda d: lx(d, d0, d1, x0, x1)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Smallest grain each photo resolution can measure: 0.87 mm in training photos, 0.29 and 0.2 mm in test photos">']
    o += band(d0, d1, x0, x1)
    o.append(f'<rect class="zone" x="{fx(0.2):.1f}" y="46" width="{fx(0.63) - fx(0.2):.1f}" height="144"/>')
    for d in DIAMS[2:]:
        o.append(LN(fx(d), 46, fx(d), 190, "gridmaj" if d in (0.063, 2.0, 63.0) else "grid"))
        o.append(T(fx(d), 206, "%g" % d, "", "middle"))
    o.append(T((x0 + x1) / 2, 227, "grain diameter in mm (log scale)", "axt", "middle"))
    rows = [("Training photos", "4.6 px/mm", 4.6, "rb-train"), ("Test photos, iPhone 14", "13.9 px/mm", 13.94, "rb-test"),
            ("Test photos, iPhone 16", "19.5 px/mm", 19.52, "rb-test")]
    for k, (name, ppm_s, ppm, c) in enumerate(rows):
        y = 68 + k * 42
        o.append(T(L - 12, y + 10, name, "rowlab", "end"))
        o.append(T(L - 12, y + 24, ppm_s, "", "end"))
        xa, xb = fx(1 / ppm), fx(4 / ppm)
        o.append(f'<rect class="{c} faint" x="{xa:.1f}" y="{y}" width="{xb - xa:.1f}" height="26"/>')
        o.append(f'<rect class="{c}" x="{xb:.1f}" y="{y}" width="{x1 - xb:.1f}" height="26"/>')
        o.append(T(xb + 9, y + 17, f"measurable from {4 / ppm:.2f} mm", "onbar"))
    o.append(T((fx(0.2) + fx(0.63)) / 2, 60, "test sands", "zonelab", "middle"))
    return "\n".join(o) + "</svg>"


def pixel_panels():
    """Left: head-A curves of one sand at three zooms on the pixel axis. Right: the same curves in mm."""
    want = {19.5: "s-model", 9.8: "s-c3", 4.6: "s-alt"}
    L_ = lv[BS]
    pick = {t: min(L_, key=lambda p: abs(p - t)) for t in want}
    W, H, L, R, Tm, B = 500, 330, 46, 12, 14, 44
    x0, x1, y0, y1 = L, W - R, Tm, H - B
    fy = lambda f: y1 - f / 100 * (y1 - y0)  # noqa: E731

    def frame(p0, p1, ticks, xlabel, aria):
        o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(aria)}">']
        for f in range(0, 101, 20):
            o.append(LN(x0, fy(f), x1, fy(f), "grid"))
            o.append(T(x0 - 7, fy(f) + 4, f, "", "end"))
        for d in ticks:
            o.append(LN(lx(d, p0, p1, x0, x1), y0, lx(d, p0, p1, x0, x1), y1, "grid"))
            o.append(T(lx(d, p0, p1, x0, x1), y1 + 16, "%g" % d, "", "middle"))
        o.append(T((x0 + x1) / 2, y1 + 36, xlabel, "axt", "middle"))
        return o

    a = frame(0.3, 1000.0, [1, 10, 100, 1000], "grain diameter in PIXELS (log scale)", "Pixel-domain curves of one sand at three zoom levels: the curve slides left as the photo is zoomed out")
    xa, xb = lx(4, 0.3, 1000, x0, x1), lx(40, 0.3, 1000, x0, x1)
    a.insert(1, f'<rect class="zone" x="{xa:.1f}" y="{y0}" width="{xb - xa:.1f}" height="{y1 - y0}"/>')
    a.append(T((xa + xb) / 2, y1 - 8, "4 to 40 px", "zonelab", "middle"))
    for t, c in want.items():
        cur = L_[pick[t]]
        pts = [(lx(g, 0.3, 1000, x0, x1), fy(v * 100)) for g, v in zip(fuse.GP, cur) if g >= 0.3]
        a.append(PL(pts, f"ln {c}"))
        a += [f'<circle class="pt {c}" cx="{x:.1f}" cy="{y:.1f}" r="2.8"/>' for x, y in pts]
    a.append(f'<rect class="frame" x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}"/>')

    b = frame(0.02, 20.0, [0.02, 0.063, 0.2, 0.63, 2, 6.3, 20], "grain diameter in MILLIMETRES (log scale)", "The same three curves divided by their scale: they land on top of each other and on the lab curve")
    grid = 10 ** np.arange(math.log10(0.02), math.log10(20) + 1e-9, 0.02)
    for t, c in want.items():
        p = pick[t]
        f = read_mm(L_[p], p, grid)
        b.append(PL([(lx(d, 0.02, 20, x0, x1), fy(v)) for d, v in zip(grid, f)], f"ln {c} ghost"))
        ok = (grid * p >= 4) & (grid * p <= 40)
        b.append(PL([(lx(d, 0.02, 20, x0, x1), fy(v)) for d, v in zip(grid[ok], f[ok])], f"ln {c}"))
    tp = [(lx(d, 0.02, 20, x0, x1), fy(v)) for d, v in zip(DIAMS, PUB[BS]) if 0.02 <= d <= 20]
    b += [f'<circle class="pt s-lab" cx="{x:.1f}" cy="{y:.1f}" r="4.2"/>' for x, y in tp]
    b.append(f'<rect class="frame" x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}"/>')
    return "\n".join(a) + "</svg>", "\n".join(b) + "</svg>", pick


def level_chart():
    W, H, L, R, Tm, B = 640, 350, 50, 176, 14, 44
    x0, x1, y0, y1 = L, W - R, Tm, H - B
    fx = lambda p: lx(p, 1.1, 22.0, x0, x1)  # noqa: E731
    fy = lambda f: y1 - f / 100 * (y1 - y0)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Share finer than 2 mm as read at each zoom level: flat for the sand, falling from close-up to wide view for the crushed stone and the gravel">']
    for f in range(0, 101, 20):
        o.append(LN(x0, fy(f), x1, fy(f), "grid"))
        o.append(T(x0 - 7, fy(f) + 4, f, "", "end"))
    for p in (1.5, 2.5, 5, 10, 20):
        o.append(LN(fx(p), y0, fx(p), y1, "grid"))
        o.append(T(fx(p), y1 + 16, "%g" % p, "", "middle"))
    o.append(T((x0 + x1) / 2, y1 + 36, "zoom level of the view, px/mm   (wide view  <-  ->  close-up)".replace("<-", "←").replace("->", "→"), "axt", "middle"))
    o.append(T(13, (y0 + y1) / 2, "% finer than 2 mm", "axt", "middle", f' transform="rotate(-90 13 {(y0 + y1) / 2:.1f})"'))
    for s, c, name in ((BS, "s-model", "Sand BS6-3"), (MUE, "s-c4", "Münster gravel"), (LIDL, "s-alt", "Lidl crushed stone")):
        pts = [(fx(p), fy(f)) for p, f in f2mm[s]]
        o.append(PL(pts, f"ln {c}"))
        o += [f'<circle class="pt {c}" cx="{x:.1f}" cy="{y:.1f}" r="3.4"/>' for x, y in pts]
        o.append(T(x1 + 10, pts[0][1] + 4, name, "endlab"))
        if s in PUB:
            o.append(LN(x0, fy(PUB[s][6]), x1, fy(PUB[s][6]), f"labline {c}"))
            o.append(T(x1 + 10, fy(PUB[s][6]) + (16 if s == BS else 4), f"lab: {PUB[s][6]:.0f} %", "", "start"))
    o.append(f'<rect class="frame" x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}"/>')
    return "\n".join(o) + "</svg>"


def scatter():
    W, H, L, R, Tm, B = 470, 440, 56, 14, 14, 46
    x0, x1, y0, y1 = L, W - R, Tm, H - B
    lo, hi = 0.06, 60.0
    fx = lambda d: lx(min(max(d, lo), hi), lo, hi, x0, x1)  # noqa: E731
    fy = lambda d: y1 - (lx(min(max(d, lo), hi), lo, hi, x0, x1) - x0) / (x1 - x0) * (y1 - y0)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Predicted against lab median grain size for held-out soils; points follow the 1 to 1 line for sands and scatter for mixed soils">']
    for d in (0.1, 0.3, 1, 3, 10, 30):
        o += [LN(fx(d), y0, fx(d), y1, "grid"), LN(x0, fy(d), x1, fy(d), "grid"),
              T(fx(d), y1 + 16, "%g" % d, "", "middle"), T(x0 - 7, fy(d) + 4, "%g" % d, "", "end")]
    o.append(LN(fx(lo), fy(lo), fx(hi), fy(hi), "one"))
    o.append(LN(fx(lo), fy(lo * 2), fx(hi / 2), fy(hi), "fac2"))
    o.append(LN(fx(lo * 2), fy(lo), fx(hi), fy(hi / 2), "fac2"))
    n = 0
    for c in ("mixed", "gravel", "sand", "beach"):
        for v in oof.values():
            if v["c"] == c and v["dp"] and v["dt"]:
                o.append(f'<circle class="dot k-{c}" cx="{fx(v["dt"]):.1f}" cy="{fy(v["dp"]):.1f}" r="3.1"/>')
                n += 1
    o.append(T((x0 + x1) / 2, y1 + 36, "lab median grain size, mm", "axt", "middle"))
    o.append(T(13, (y0 + y1) / 2, "predicted median grain size, mm", "axt", "middle", f' transform="rotate(-90 13 {(y0 + y1) / 2:.1f})"'))
    o.append(f'<rect class="frame" x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}"/>')
    return "\n".join(o) + "</svg>", n


PIPE = """<svg viewBox="0 0 1000 250" role="img" aria-label="Pipeline: a tray photo and its scale are cut into tiles at several zooms, a CNN predicts a pixel-domain curve and a millimetre curve, and the zoom levels are merged into the 11-point sieve curve">
<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="ahead"/></marker></defs>
<rect class="box" x="10" y="85" width="140" height="80"/><text x="80" y="119" class="boxt" text-anchor="middle">Tray photo</text><text x="80" y="138" text-anchor="middle">+ scale in px/mm</text>
<rect class="box" x="210" y="85" width="140" height="80"/><text x="280" y="119" class="boxt" text-anchor="middle">256 px tiles</text><text x="280" y="138" text-anchor="middle">at up to 9 zooms</text>
<rect class="box" x="410" y="85" width="140" height="80"/><text x="480" y="119" class="boxt" text-anchor="middle">ConvNeXt</text><text x="480" y="138" text-anchor="middle">18 fold models</text>
<rect class="box key" x="610" y="20" width="190" height="84"/><text x="705" y="48" class="boxt" text-anchor="middle">Head A</text><text x="705" y="67" text-anchor="middle">% finer than d PIXELS</text><text x="705" y="84" text-anchor="middle">16 sizes, valid at any zoom</text>
<rect class="box" x="610" y="146" width="190" height="84"/><text x="705" y="174" class="boxt" text-anchor="middle">Head B</text><text x="705" y="193" text-anchor="middle">11 points in mm</text><text x="705" y="210" text-anchor="middle">given the px/mm</text>
<rect class="box" x="880" y="85" width="110" height="80"/><text x="935" y="119" class="boxt" text-anchor="middle">Merge zooms</text><text x="935" y="138" text-anchor="middle">11-point curve</text>
<line class="arrow" x1="150" y1="125" x2="207" y2="125" marker-end="url(#ah)"/><text x="180" y="116" text-anchor="middle">rescale</text>
<line class="arrow" x1="350" y1="125" x2="407" y2="125" marker-end="url(#ah)"/><text x="380" y="116" text-anchor="middle">crop</text>
<path class="arrow" d="M550,110 L607,66" marker-end="url(#ah)"/><path class="arrow" d="M550,140 L607,184" marker-end="url(#ah)"/>
<path class="arrow" d="M800,62 L877,108" marker-end="url(#ah)"/><text x="842" y="66" text-anchor="middle">&#247; px/mm</text>
<path class="arrow" d="M800,188 L877,142" marker-end="url(#ah)"/><text x="846" y="196" text-anchor="middle">sub-pixel</text><text x="846" y="210" text-anchor="middle">sizes only</text>
</svg>"""


def bars(rows, vmax, fmt="{:.1f}"):
    o = ['<div class="bars">']
    for label, sub, v, kind in rows:
        o.append(f'<div class="bar-label">{esc(label)}<span>{esc(sub)}</span></div>'
                 f'<div class="bar-val">{fmt.format(v)}</div>'
                 f'<div class="bar-track"><div class="bar {kind}" style="width:{100 * v / vmax:.1f}%"></div></div>')
    return "\n".join(o) + "</div>"


def legend(items):
    return '<div class="legend">' + "".join(f'<span><i class="sw {c}"></i>{esc(t)}</span>' for c, t in items) + "</div>"


def fig(num, title, body, cap, cls_=""):
    return (f'<figure class="fig {cls_}"><div class="figstrip"><b>Fig. {num}</b><span>{esc(title)}</span></div>'
            f'<div class="figbody">{body}</div><figcaption>{cap}</figcaption></figure>')


# ------------------------------------------------------------------ figures
hero = gsd([dict(y=PUB[BS], c="s-lab"), dict(y=P2[BS], c="s-model")], d0=0.002, W=1000, H=420, gap=(PUB[BS], P2[BS]),
           big=(f"{pub_emd[BS]:.1f}", "score for this soil (lower is better)"),
           aria=f"Predicted and lab grain-size curve of the public test sand; the two nearly coincide, score {pub_emd[BS]:.1f}")
pxa, pxb, pick = pixel_panels()
sc_svg, n_sc = scatter()
trio = ""
for s, name in ((BS, "Sand, Airbus BS6-3"), (AUD, "Till, Audorfring"), (MUE, "Cobble gravel, Münster")):
    trio += ('<div class="mini"><h4>' + esc(name) + "</h4>" + gsd(
        [dict(y=PUB[s], c="s-lab"), dict(y=P2[s], c="s-model")], W=350, H=290, gap=(PUB[s], P2[s]), short=True,
        xt=[0.063, 0.63, 6.3, 63], big=(f"{pub_emd[s]:.1f}", "score"),
        aria=f"{name}: predicted against lab curve, score {pub_emd[s]:.1f}") + "</div>")
priv = gsd([dict(y=P2[s], c="s-model", thin=True) for s in sands]
           + [dict(y=P1[LIDL], c="s-alt dashed"), dict(y=P2[LIDL], c="s-alt")], W=1000, H=400,
           aria="Submitted curves for the seven private soils: six sands and two readings of the crushed stone")
abl = bars([(a, b, v, "muted" if i == 0 else "model") for i, (a, b, v) in enumerate(stages)], max(v for _, _, v in stages))
clsbars = bars([(name, f"{cstat[c][2]} soils, median {cstat[c][1]:.1f}", cstat[c][0], "model" if c in ("beach", "sand") else "muted")
                for c, name in CLASSES], max(m for m, _, _ in cstat.values()))
privbars = bars([
    ("Round 2, telescoping for the stone", "final, best of our two", PRIVATE["v2 auto"], "model"),
    ("Round 2, zoom average for the stone", "final, second file", PRIVATE["v2 zoom"], "model soft"),
    ("Round 1, telescoping + larger size shift", "12 models", PRIVATE["v1 auto shift"], "muted"),
    ("Round 1, zoom average", "12 models", PRIVATE["v1 zoom"], "muted"),
    ("Hosts' public GRAI3 demo on the same photos", "reference only, never selected", PRIVATE["api"], "alt"),
], 13.0, "{:.2f}")

lidl_lv = f2mm[LIDL]
S = dict(
    cv1=f"{stages[0][2]:.0f}", cv2=f"{stages[1][2]:.1f}", bag3=f"{stages[4][2]:.1f}", final=f"{stages[5][2]:.1f}",
    bs=f"{pub_emd[BS]:.1f}", aud=f"{pub_emd[AUD]:.0f}", mue=f"{pub_emd[MUE]:.0f}",
    sand=f"{cstat['sand'][0]:.1f}", beach=f"{cstat['beach'][0]:.1f}", n_oof=n_oof,
    lidl_close=f"{lidl_lv[0][1]:.0f}", lidl_wide=f"{min(f for _, f in lidl_lv):.0f}",
    lidl_zoom2=f"{P1[LIDL][6]:.0f}", lidl_tele2=f"{P2[LIDL][6]:.0f}", gain=f"{lidl_gain:.1f}",
)

# ------------------------------------------------------------------ page
CSS = (HERE / "writeup.css").read_text(encoding="utf-8")
BODY = (HERE / "writeup_body.html").read_text(encoding="utf-8")
F = dict(
    FIG_HERO=fig(1, "Public test sand, model against lab", '<div class="scroll">' + hero + "</div>" + legend([("s-lab", "lab sieve curve"), ("s-model", "model, from three photos"), ("gap", "the score: area between the two")]),
                 "The public test sand, HPC_Airbus BS6-3. The header row is the one printed on lab grain-size sheets. The score is the shaded area between the two curves on this log axis. A perfect prediction scores 0; guessing one typical curve for every soil scores about 90 on the public soils."),
    FIG_PHOTOS=fig(2, "One patch of sand at two magnifications",
                   '<div class="photos"><div><img src="img/sand_native.jpg" width="420" height="420" alt="Close-up of sand in which single grains are visible"><p>As in the test set: 19.5 px/mm, 21 mm across</p></div>'
                   '<div><img src="img/sand_train_res.jpg" width="420" height="420" alt="The same patch as coarse pixel squares; no single grain can be made out"><p>The same patch as a training photo would hold it: 4.6 px/mm</p></div></div>',
                   "Left, a patch of a test photo. Right, the same patch at the resolution of the training photos; each square is one pixel. The grains that make up most of this soil are smaller than a pixel."),
    FIG_RULER=fig(3, "What each photo resolution can measure", '<div class="scroll">' + ruler() + "</div>",
                  "Solid bars start where a grain is 4 pixels wide, about the smallest size a network can measure. The pale part is 1 to 4 pixels: visible as texture only. The shaded column is where the test sands hold most of their mass. Training photos cannot show it."),
    FIG_PIXEL=fig(4, "The same sand at three zoom levels", '<div class="two">' + pxa + pxb + "</div>" + legend(
        [("s-model", f"{pick[19.5]:g} px/mm (full size)"), ("s-c3", f"{pick[9.8]:g} px/mm"), ("s-alt", f"{pick[4.6]:g} px/mm"), ("dotlab", "lab curve")]),
                  "Real model output for the public sand. Left: in pixel units the curve slides left each time the photo is shrunk. Right: divide by each view's px/mm and the three curves agree with each other and with the lab. Solid lines mark the sizes each view can measure (4 to 40 px); the thin lines outside that range are guesses."),
    FIG_PIPE=fig(5, "From photo to curve", '<div class="scroll">' + PIPE + "</div>",
                 "Head A carries the method. Head B only fills in sizes smaller than half a pixel, which no view can see."),
    FIG_ABL=fig(6, "Score on the public sand as the pieces were added", abl,
                f"Score for HPC_Airbus BS6-3 (lower is better). Borrowed soils account for almost all of the gain. For scale, the hosts' published GRAI3 model scores 7.4 on this soil through its public demo."),
    FIG_STONE=fig(7, "Why close-ups misread stones",
                  '<div class="stone"><div class="photos"><div><img src="img/stone_wide.jpg" width="390" height="520" alt="Tray of angular crushed stone with pieces up to several centimetres"><p>Wide view of the crushed stone. The square is one full-size tile.</p></div>'
                  '<div><img src="img/stone_close.jpg" width="384" height="384" alt="Close-up tile filled by the speckled face of a single stone"><p>That tile, 18 mm across: the face of one stone</p></div></div>'
                  "<div>" + level_chart() + "</div></div>",
                  f"Each point is the share of soil finer than 2 mm, read from one zoom level alone. For the sand every level agrees. For the crushed stone the answer falls from {S['lidl_close']} % in close-ups to about {S['lidl_wide']} % in the widest views. The Münster gravel shows the same slope, and its lab value sits below even the widest view."),
    FIG_PRIV=fig(8, "What we submitted for the seven private soils", '<div class="scroll">' + priv + "</div>" + legend(
        [("s-model", "six sands (same in both files)"), ("s-alt dashed", "crushed stone, zoom average"), ("s-alt", "crushed stone, telescoping")]),
                 "The two final files share the sand rows and disagree only on the crushed stone. The lab curves of these soils were never published, so no truth is drawn."),
    FIG_OOF=fig(9, "Held-out soils the models never saw", '<div class="two wide-left"><div>' + clsbars + "</div><div>" + sc_svg + legend(
        [("k-beach", "beach sands"), ("k-sand", "Montreal sands"), ("k-gravel", "gravels"), ("k-mixed", "mixed")]) + "</div></div>",
                f"Left: mean score by soil type over {n_oof} borrowed soils, each predicted by a fold model that did not train on it. Right: predicted against lab median grain size for the {n_sc} of them whose median the lab measured; dashed lines are a factor of two. Sands follow the diagonal. Mixed soils do not."),
    FIG_TRIO=fig(10, "The three public test soils", '<div class="three">' + trio + "</div>" + legend([("s-lab", "lab"), ("s-model", "model"), ("gap", "score")]),
                 "One success and two failures. These three soils do not count for the final ranking."),
    FIG_FINAL=fig(11, "Private leaderboard score of every image-only file we submitted", privbars,
                  "Mean score over the seven private soils, as returned by Kaggle after the deadline. Lower is better."),
)
for k, v in S.items():
    BODY = BODY.replace("{{" + k + "}}", str(v))
for k, v in F.items():
    BODY = BODY.replace("<!--" + k + "-->", v)
assert "{{" not in BODY and "<!--FIG" not in BODY, "unfilled placeholder"
HEAD = ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>Sieve curves in pixels</title>\n"
        '<meta name="claude:search" content="Solution write-up for a Kaggle competition on predicting soil grain-size curves from tray photos. '
        "It explains a scale-equivariant CNN that reads the sieve curve in pixel units, the public external datasets used, how zoom levels are merged, "
        'validation on held-out soils and the final leaderboard scores. A long illustrated article with lab-sheet style charts, photos and a pipeline diagram.">\n'
        '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
        '<link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..900&family=IBM+Plex+Mono:wght@400;500&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap" rel="stylesheet">\n'
        "<style>\n" + CSS + "\n</style>\n</head>\n")
(OUT / "index.html").write_text(HEAD + BODY + "\n</html>\n", encoding="utf-8")
print("wrote", OUT / "index.html", (OUT / "index.html").stat().st_size, "bytes")
