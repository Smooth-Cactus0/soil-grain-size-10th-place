"""Scale-equivariant grain-size network — honest, image-only (runs on hades).

Idea: a sieve curve is a statement about grain diameters in mm, but a CNN sees
pixels. So the network predicts the curve in PIXEL units ("what mass fraction is
finer than d pixels?"), and the known px/mm of each photo converts that to mm
afterwards. Zooming a training photo out by s shifts its pixel-curve by log(s),
which gives unlimited consistent training pairs and lets a model trained on
4.6 px/mm photos read native-resolution test photos (14-19.5 px/mm), where sand
grains are as many pixels wide as gravel is in the training photos.

Two heads on one backbone:
  A  pixel-domain CDF at 16 log-spaced pixel diameters (equivariant, any zoom)
  B  mm-domain 11-point competition curve, told the px/mm (conventional)

Training data: the 24 competition soils (photos + the hosts' public Zenodo sieve
curves) and, optionally, public external photo sets with lab sieve data
(--ext: Photogranulometry v1.0, SandSnap). No GRAI3 model, no digitised figures,
no leaderboard-probed values.

usage:
  python train.py --data DIR --out DIR --tag run1 [--ext EXT] [--folds 6] [--fold -1]
"""
import argparse
import json
import math
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

cv2.setNumThreads(0)

DIAMS = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2.0, 6.3, 20.0, 63.0, 200.0])
LOGW = np.diff(np.log10(DIAMS))
GP = 10 ** np.arange(-0.75, 3.001, 0.25)  # 16 pixel diameters: 0.178 .. 1000 px
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


# ----------------------------------------------------------------- labels
class Curves:
    def __init__(self, path):
        raw = json.load(open(path))
        self.c = {k: (np.log10(np.array(v["d"])), np.array(v["f"])) for k, v in raw.items()}

    def finer(self, sid, d_mm):
        """Percent finer than d_mm (array), log-linear interpolation."""
        x, f = self.c[sid]
        q = np.log10(np.asarray(d_mm, float))
        out = np.interp(q, x, f, right=100.0)
        below = q < x[0]  # ramp to zero one decade below the finest lab point
        out[below] = f[0] * np.clip(1 - (x[0] - q[below]), 0, 1)
        return out

    def known(self, sid, d_mm):
        """False where the lab did not measure (finer than its last sieve, with fines present)."""
        x, f = self.c[sid]
        return ~((np.log10(np.asarray(d_mm, float)) < x[0] - 1e-9) & (f[0] > 5.0))


def make_folds(labels, k, thr=8.0):
    """Group near-duplicate soils (label EMD < thr) so they share a fold."""
    ids = list(labels.index)
    Y = labels.to_numpy(float)
    n = len(ids)
    D = np.abs(Y[:, None, :10] - Y[None, :, :10]) @ LOGW
    grp = list(range(n))

    def find(a):
        while grp[a] != a:
            a = grp[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] < thr:
                grp[find(i)] = find(j)
    roots = {}
    for i in range(n):
        roots.setdefault(find(i), []).append(i)
    groups = sorted(roots.values(), key=lambda g: (-len(g), g[0]))
    folds = [[] for _ in range(k)]
    for g in groups:  # largest group to the currently smallest fold
        min(folds, key=len).extend(g)
    return {ids[i]: f for f, members in enumerate(folds) for i in members}, [[ids[i] for i in g] for g in groups]


def ext_fold(soil, k):
    """Deterministic fold of an external soil (pg_0123 -> 123 % k); -1 = never held out."""
    if soil.startswith("pg_"):
        return int(soil.split("_")[1]) % k
    if soil.startswith("ss_"):  # SandSnap: hold out whole beach sites (tile set: per sample)
        site = soil.rsplit("_", 3)[0]
        return zlib.crc32((soil if "tiles" in site else site).encode()) % k
    return -1


# ----------------------------------------------------------------- images
def imread(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_rect(data, row):
    img = imread(Path(data) / "photos" / row.fid)
    assert img.shape[1] == row.w and img.shape[0] == row.h, (row.fid, img.shape)
    return np.ascontiguousarray(img[row.y0:row.y1, row.x0:row.x1])


def augment(x, rng):
    """x: uint8 RGB crop. Photometric + sensor-like degradations."""
    k = rng.integers(4)
    if k:
        x = np.rot90(x, k)
    if rng.random() < 0.5:
        x = x[:, ::-1]
    x = np.ascontiguousarray(x)
    if rng.random() < 0.4:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.2))
    if rng.random() < 0.5:
        ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(35, 95))])
        x = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    x = x.astype(np.float32)
    if rng.random() < 0.3:
        x += rng.normal(0, rng.uniform(2, 8), x.shape).astype(np.float32)
    x *= rng.uniform(0.93, 1.07, 3).astype(np.float32)  # white balance
    g = x.mean(2, keepdims=True)
    sat = 0.0 if rng.random() < 0.15 else rng.uniform(0.6, 1.3)
    x = g + (x - g) * sat
    m = x.mean()
    x = (x - m) * rng.uniform(0.75, 1.3) + m * rng.uniform(0.75, 1.3)
    x = np.clip(x, 0, 255) / 255.0
    x = x ** rng.uniform(0.8, 1.25) * 255.0
    return x


def to_tensor(x):
    return torch.from_numpy(((x.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())


class TrainSet(torch.utils.data.Dataset):
    """Competition soils (cached in RAM) plus optional external photos (read from disk)."""

    def __init__(self, rows, imgs, curves, crop, n, seed, ext=None, src_w=None, pmax=26.0):
        self.rows, self.imgs, self.curves = rows, imgs, curves
        self.crop, self.n, self.seed, self.pmax = crop, n, seed, pmax
        self.by_soil = {}
        for i, r in enumerate(rows):
            self.by_soil.setdefault(r.sample_id, []).append(i)
        self.soils = sorted(self.by_soil)
        self.src_names, self.src_p = ["comp"], [1.0]
        if ext:
            self.ext_rows, self.ext_curves, self.ext_root = ext
            self.ext_by = {}
            for i, r in enumerate(self.ext_rows):
                self.ext_by.setdefault(r.source, {}).setdefault(r.soil, {}).setdefault(r.level, []).append(i)
            self.ext_soils = {s: sorted(v) for s, v in self.ext_by.items()}
            w = {"comp": 0.4, "pg": 0.45, "sandsnap": 0.15}
            w.update(src_w or {})
            self.src_names = ["comp"] + [s for s in sorted(self.ext_by) if w.get(s, 0) > 0]
            p = np.array([w.get(s, 0.0) for s in self.src_names])
            self.src_p = (p / p.sum()).tolist()

    def __len__(self):
        return self.n

    def _crop(self, img, ppm, rng):
        C = self.crop
        H, W = img.shape[:2]
        smin = C / (min(H, W) - 2)
        smax = max(min(1.3, self.pmax / ppm), smin)
        s = math.exp(rng.uniform(math.log(smin), math.log(smax)))
        src = min(int(round(C / s)), min(H, W))
        s = C / src
        y = rng.integers(0, H - src + 1)
        x = rng.integers(0, W - src + 1)
        patch = cv2.resize(img[y:y + src, x:x + src], (C, C),
                           interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        return patch, ppm * s

    def __getitem__(self, idx):
        rng = np.random.default_rng((self.seed, idx))
        src = self.src_names[rng.choice(len(self.src_names), p=self.src_p)]
        if src == "comp":
            sid = self.soils[rng.integers(len(self.soils))]
            i = self.by_soil[sid][rng.integers(len(self.by_soil[sid]))]
            patch, p = self._crop(self.imgs[i], self.rows[i].ppm, rng)
            cv = self.curves
        else:
            sid = self.ext_soils[src][rng.integers(len(self.ext_soils[src]))]
            levels = self.ext_by[src][sid]
            lv = sorted(levels)[rng.integers(len(levels))]
            r = self.ext_rows[levels[lv][rng.integers(len(levels[lv]))]]
            patch, p = self._crop(imread(Path(self.ext_root) / r.path), r.ppm, rng)
            cv = self.ext_curves
        dA = GP / p
        f32 = lambda v: torch.tensor(np.asarray(v, np.float32))  # noqa: E731
        return (to_tensor(augment(patch, rng)), f32(math.log10(p)),
                f32(cv.finer(sid, dA) / 100.0), f32(cv.known(sid, dA)),
                f32(cv.finer(sid, DIAMS) / 100.0), f32(cv.known(sid, DIAMS)))


# ----------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.body = timm.create_model(arch, pretrained=True, num_classes=0)
        d = self.body.num_features
        self.headA = nn.Linear(d, len(GP) + 1)
        self.ppm_freq = nn.Parameter(torch.tensor([1.0, 2.0, 4.0, 8.0]), requires_grad=False)
        self.headB = nn.Sequential(nn.Linear(d + 9, 256), nn.GELU(), nn.Linear(256, len(DIAMS) + 1))

    def forward(self, x, logp):
        f = self.body(x)
        a = torch.cumsum(F.softmax(self.headA(f).float(), -1), -1)[:, :-1]
        z = logp[:, None]
        e = torch.cat([z, torch.sin(z * self.ppm_freq), torch.cos(z * self.ppm_freq)], 1)
        b = torch.cumsum(F.softmax(self.headB(torch.cat([f.float(), e], 1)), -1), -1)[:, :-1]
        return a, b


@torch.no_grad()
def predict_views(model, rect, ppm, targets, crop, dev, max_crops=36, bs=96):
    """For each target px/mm: tile the (rescaled) soil rectangle, average both heads.

    Returns list of dict(p, n, a_mean, a_std, b_mean, b_std)."""
    out = []
    H, W = rect.shape[:2]
    for p in targets:
        s = p / ppm
        if s > 1.35:
            continue
        h, w = int(round(H * s)), int(round(W * s))
        if min(h, w) < crop:
            continue
        img = rect if abs(s - 1) < 1e-6 else cv2.resize(
            rect, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        ys = np.unique(np.linspace(0, h - crop, max(1, math.ceil((h - crop) / (crop * 0.6)) + 1)).astype(int))
        xs = np.unique(np.linspace(0, w - crop, max(1, math.ceil((w - crop) / (crop * 0.6)) + 1)).astype(int))
        pos = [(y, x) for y in ys for x in xs]
        if len(pos) > max_crops:
            pos = [pos[i] for i in np.linspace(0, len(pos) - 1, max_crops).astype(int)]
        A, B = [], []
        for i in range(0, len(pos), bs):
            xb = torch.stack([to_tensor(img[y:y + crop, x:x + crop]) for y, x in pos[i:i + bs]]).to(dev)
            xb = torch.cat([xb, xb.flip(3)]).contiguous(memory_format=torch.channels_last)
            lp = torch.full((len(xb),), math.log10(p), device=dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                a, b = model(xb, lp)
            n = len(xb) // 2
            A.append(((a[:n] + a[n:]) / 2).float().cpu().numpy())
            B.append(((b[:n] + b[n:]) / 2).float().cpu().numpy())
        A, B = np.concatenate(A), np.concatenate(B)
        out.append(dict(p=float(p), n=len(pos), a_mean=A.mean(0), a_std=A.std(0), b_mean=B.mean(0), b_std=B.std(0)))
    return out


def view_targets(ppm, rect, crop):
    """px/mm values to evaluate: native-ish steps down to the widest view that fits."""
    pmin = ppm * crop / (min(rect.shape[:2]) - 2)
    t = [ppm, ppm / 1.5, ppm / 2, ppm / 3, ppm / 4.25, 4.6, 3.2, 2.3, pmin * 1.02]
    t = sorted({round(v, 3) for v in t if pmin <= v <= ppm * 1.001}, reverse=True)
    keep = []
    for v in t:  # drop near-duplicates (< 12% apart)
        if not keep or keep[-1] / v > 1.12:
            keep.append(v)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--arch", default="convnext_tiny.in12k_ft_in1k")
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--fold", type=int, default=-1, help="-1 = all folds; -2 = one model on all soils")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--no_test", action="store_true")
    ap.add_argument("--ext", default=None, help="dir with ext_manifest.csv + ext_curves.json (public external data)")
    ap.add_argument("--src_w", default="", help="sampling weights, e.g. comp:0.4,pg:0.45,sandsnap:0.15")
    ap.add_argument("--ext_eval_tiles", type=int, default=4)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(Path(a.data) / "manifest.csv")
    labels = pd.read_csv(Path(a.data) / "labels11.csv").set_index("sample_id")
    curves = Curves(Path(a.data) / "curves.json")
    fold_of, groups = make_folds(labels, a.folds)
    json.dump(dict(fold_of=fold_of, groups=groups, args=vars(a)), open(out / "folds.json", "w"), indent=1)
    print("groups:", groups, flush=True)

    tr_rows = [r for r in man[man.split == "train"].itertuples()]
    te_rows = [r for r in man[man.split == "test"].itertuples()]
    t0 = time.time()
    tr_imgs = [load_rect(a.data, r) for r in tr_rows]
    print(f"loaded {len(tr_imgs)} train rects in {time.time() - t0:.0f}s", flush=True)

    em, ext_curves = None, None
    src_w = {k: float(v) for k, v in (kv.split(":") for kv in a.src_w.split(",") if kv)}
    if a.ext:
        em = pd.read_csv(Path(a.ext) / "ext_manifest.csv")
        ext_curves = Curves(Path(a.ext) / "ext_curves.json")
        print(f"external: {len(em)} files, soils {em.groupby('source').soil.nunique().to_dict()}", flush=True)

    fold_list = [a.fold] if a.fold != -1 else list(range(a.folds))
    for fold in fold_list:
        t0 = time.time()
        held = {s for s, f in fold_of.items() if f == fold}  # empty when fold == -2
        idx = [i for i, r in enumerate(tr_rows) if r.sample_id not in held]
        ext, ext_held = None, None
        if em is not None:
            is_held = em.soil.map(lambda s: ext_fold(s, a.folds) == fold)
            ext = ([r for r in em[~is_held].itertuples()], ext_curves, a.ext)
            ext_held = em[is_held]
        ds = TrainSet([tr_rows[i] for i in idx], [tr_imgs[i] for i in idx], curves,
                      a.crop, a.steps * a.bs, a.seed * 1000 + fold + 7, ext=ext, src_w=src_w)
        print(f"fold {fold}: sources {dict(zip(ds.src_names, np.round(ds.src_p, 2)))}", flush=True)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, num_workers=a.workers, drop_last=True,
                                         persistent_workers=False, prefetch_factor=4)
        torch.manual_seed(a.seed * 1000 + fold)
        model = Net(a.arch).to(dev).to(memory_format=torch.channels_last)
        ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998))
        heads = [p for n, p in model.named_parameters() if not n.startswith("body.") and p.requires_grad]
        opt = torch.optim.AdamW([dict(params=model.body.parameters(), lr=a.lr),
                                 dict(params=heads, lr=a.lr * 10)], weight_decay=0.05)
        warm = 150
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda st: min(1, (st + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, st / a.steps))))
        scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
        model.train()
        run = [0.0, 0.0]
        for st, batch in enumerate(dl):
            x, lp, tA, mA, tB, mB = [t.to(dev, non_blocking=True) for t in batch]
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                pa, pb = model(x, lp)
            la = ((pa - tA).abs() * mA).sum() / mA.sum().clamp(min=1) * 100
            lb = ((pb[:, :10] - tB[:, :10]).abs() * mB[:, :10]).sum() / mB[:, :10].sum().clamp(min=1) * 100
            opt.zero_grad(set_to_none=True)
            scaler.scale(la + lb).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update_parameters(model)
            run[0] = 0.98 * run[0] + 0.02 * la.item()
            run[1] = 0.98 * run[1] + 0.02 * lb.item()
            if (st + 1) % 200 == 0:
                print(f"fold {fold} step {st + 1}/{a.steps} lossA {run[0]:.2f} lossB {run[1]:.2f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        net = ema.module.eval()

        recs = []
        todo = [(r, tr_imgs[i]) for i, r in enumerate(tr_rows) if r.sample_id in held]
        if not a.no_test:
            todo += [(r, None) for r in te_rows]
        for r, rect in todo:
            if rect is None:
                rect = load_rect(a.data, r)
            for v in predict_views(net, rect, r.ppm, view_targets(r.ppm, rect, a.crop), a.crop, dev):
                recs.append(dict(fold=fold, fid=r.fid, split=r.split, sample_id=r.sample_id, ppm=r.ppm, **v))
        if ext_held is not None and len(ext_held):  # out-of-fold external soils: a large honest check
            rng = np.random.default_rng(fold)
            for (soil, level), g in ext_held.groupby(["soil", "level"]):
                rows_ = list(g.itertuples())
                if level != "lo" and len(rows_) > a.ext_eval_tiles:
                    rows_ = [rows_[i] for i in rng.choice(len(rows_), a.ext_eval_tiles, replace=False)]
                for r in rows_:
                    img = imread(Path(a.ext) / r.path)
                    for v in predict_views(net, img, r.ppm, view_targets(r.ppm, img, a.crop), a.crop, dev, max_crops=12):
                        recs.append(dict(fold=fold, fid=r.path, split=r.source, sample_id=soil, ppm=r.ppm, **v))
        np.save(out / f"preds_fold{fold}.npy", np.array(recs, dtype=object), allow_pickle=True)
        # keep every fold model (half precision) so read-out changes need no retraining
        torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in net.state_dict().items()},
                   out / ("model_full.pt" if fold == -2 else f"model_fold{fold}.pt"))
        # quick in-fold readout: head B at the matched scale, per held-out soil
        if held:
            sc = []
            for sid in sorted(held):
                b = np.mean([v["b_mean"] for v in recs if v["sample_id"] == sid and v["p"] <= 5.8], 0) * 100
                sc.append(float(np.abs(b[:10] - labels.loc[sid].to_numpy(float)[:10]) @ LOGW))
            print(f"fold {fold} headB held-out EMD: " + " ".join(f"{s}={e:.1f}" for s, e in zip(sorted(held), sc))
                  + f" | mean {np.mean(sc):.2f}", flush=True)
        print(f"fold {fold} done in {time.time() - t0:.0f}s", flush=True)
        del model, ema, net, opt, dl, ds
        torch.cuda.empty_cache()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
