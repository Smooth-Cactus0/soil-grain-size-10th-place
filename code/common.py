"""Shared utilities: paths, data loading, metric, photo-to-sample mapping."""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "soil-grain-size-from-photos"
TRAIN_PHOTOS = DATA / "Training-All_Photos_updated" / "Training-All_Photos_updated"
TEST_PHOTOS = DATA / "Test_All_Photos" / "Test_All_Photos"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Eleven DIN EN ISO 14688-1 support points (mm)
DIAMS = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2.0, 6.3, 20.0, 63.0, 200.0])
COLS = ["0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200"]
# Interval widths on log10 axis (10 intervals, left-endpoint rectangle rule)
LOGW = np.diff(np.log10(DIAMS))  # ~0.5 each, sums to exactly 5.0


def emd_score(pred: np.ndarray, true: np.ndarray) -> float:
    """Log-weighted EMD between cumulative curves (percent units).

    Rectangle rule with left endpoints over the 10 intervals: this is the
    discrete Wasserstein-1 distance on the log-diameter axis. Range [0, 500].
    Accepts single curves (11,) or batches (n, 11); returns mean over batch.
    """
    pred = np.atleast_2d(np.asarray(pred, dtype=float))
    true = np.atleast_2d(np.asarray(true, dtype=float))
    per_sample = np.abs(pred[:, :10] - true[:, :10]) @ LOGW
    return float(per_sample.mean())


def emd_per_sample(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    pred = np.atleast_2d(np.asarray(pred, dtype=float))
    true = np.atleast_2d(np.asarray(true, dtype=float))
    return np.abs(pred[:, :10] - true[:, :10]) @ LOGW


def load_train_labels() -> pd.DataFrame:
    df = pd.read_csv(DATA / "Training_labels_updated.csv")
    return df.set_index("sample_id")


def load_sample_submission() -> pd.DataFrame:
    df = pd.read_csv(DATA / "sample_submission.csv")
    return df.set_index("sample_id")


def load_ppm() -> pd.DataFrame:
    return pd.read_csv(DATA / "ppm_updated.csv")


# --- photo filename parsing -------------------------------------------------

_TRAIN_RE = re.compile(r"^(?P<cam>.+?)_(?P<sid>[FGH]\d{3})_(?P<idx>\d+)\.jpe?g$", re.I)


def _norm_test_name(stem: str) -> str:
    """Normalize a test photo stem to its sample_id in sample_submission.csv."""
    # strip camera prefix (iPhone14_, iPhone16_, iPhone_16_, etc.)
    s = re.sub(r"^iPhone[_ ]?1[46]_", "", stem, flags=re.I)
    # strip trailing photo index "(n)"
    s = re.sub(r"\s*\(\d+\)\s*$", "", s).strip()
    # unicode → ascii (Münster → Munster), then fix to submission spelling
    s2 = s.replace("ü", "ue").replace("Ü", "Ue")
    s2 = unicodedata.normalize("NFKD", s2).encode("ascii", "ignore").decode()
    s2 = s2.replace(",", "_")  # "9,0-10m" → "9_0-10m"
    return s2


def photo_index() -> pd.DataFrame:
    """One row per photo: path, split, sample_id, camera key."""
    rows = []
    for p in sorted(TRAIN_PHOTOS.iterdir()):
        m = _TRAIN_RE.match(p.name)
        if not m:
            rows.append(dict(path=str(p), split="train", sample_id=None, camera=None, ok=False))
            continue
        cam = m.group("cam")
        rows.append(dict(path=str(p), split="train", sample_id=m.group("sid"), camera=cam, ok=True))
    sub_ids = set(load_sample_submission().index)
    for p in sorted(TEST_PHOTOS.iterdir()):
        cam = "iPhone 16" if re.match(r"^iPhone[_ ]?16", p.stem, re.I) else "iPhone 14"
        sid = _norm_test_name(p.stem)
        rows.append(dict(path=str(p), split="test", sample_id=sid, camera=cam, ok=sid in sub_ids))
    return pd.DataFrame(rows)


CAMERA_PPM = {
    "Motorola_Edge": 11.492,
    "Motorola_Edge_60_fusion": 12.465,
    "Samsung_A52": 26.33,
    "iPhone 14": 13.942,
    "iPhone 16": 19.525,
}

# native long-side pixel counts from ppm_updated.csv; distributed files are often
# downscaled, so effective ppm = CAMERA_PPM * actual_long_side / NATIVE_LONG
NATIVE_LONG = {
    "Motorola_Edge": 4000,
    "Motorola_Edge_60_fusion": 4096,
    "Samsung_A52": 9248,
    "iPhone 14": 4032,
    "iPhone 16": 5712,
}


def eff_ppm(camera: str, width: int, height: int) -> float:
    return CAMERA_PPM[camera] * max(width, height) / NATIVE_LONG[camera]


def find_soil_window(gray: "np.ndarray", side: int, dark=55, bright=235,
                     center_pull=0.15) -> tuple:
    """Locate the side x side window with the fewest tray/LED pixels.

    gray: 2D uint8 array. Returns (x0, y0). Scans on an 8x downscaled grid via
    integral image; ties broken toward image center.
    """
    import numpy as _np
    ds = 8
    g = gray[::ds, ::ds].astype(float)
    bad = ((g < dark) | (g > bright)).astype(float)
    s = side // ds
    if s >= min(g.shape):
        return 0, 0
    ii = _np.pad(bad, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    H, W = g.shape
    ys = _np.arange(0, H - s)
    xs = _np.arange(0, W - s)
    cost = (ii[ys + s][:, xs + s] - ii[ys + s][:, xs] - ii[ys][:, xs + s] + ii[ys][:, xs])
    cy, cx = (H - s) / 2, (W - s) / 2
    dy = (ys[:, None] - cy) ** 2 + (xs[None, :] - cx) ** 2
    cost = cost / (s * s) + center_pull * dy / (H * H + W * W)
    iy, ix = _np.unravel_index(_np.argmin(cost), cost.shape)
    return int(xs[ix] * ds), int(ys[iy] * ds)


def enforce_valid(curve: np.ndarray) -> np.ndarray:
    """Clip to [0,100], enforce monotone non-decreasing, force 100 at 200mm."""
    c = np.clip(np.asarray(curve, dtype=float), 0, 100)
    c = np.maximum.accumulate(c)
    c[-1] = 100.0
    return c


def write_submission(preds: pd.DataFrame, path: Path) -> None:
    """preds: index sample_id, columns COLS. Validates before writing."""
    sub = load_sample_submission()
    assert set(preds.index) == set(sub.index), "sample_id mismatch"
    preds = preds.loc[sub.index, COLS]
    arr = preds.to_numpy(float)
    assert (arr >= 0).all() and (arr <= 100).all(), "values outside [0,100]"
    assert (np.diff(arr, axis=1) >= -1e-9).all(), "non-monotone rows"
    assert np.allclose(arr[:, -1], 100.0), "last col must be 100"
    out = preds.round(4).reset_index()
    out.to_csv(path, index=False)
    print(f"wrote {path} ({len(out)} rows)")
