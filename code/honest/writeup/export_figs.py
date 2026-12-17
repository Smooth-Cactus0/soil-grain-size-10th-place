"""Render every figure of the built write-up page to a PNG (for pasting into a Kaggle post).

usage: python export_figs.py <site_dir> <out_dir>
       site_dir is the folder build_writeup.py wrote (index.html + img/). Needs Microsoft Edge.

Each figure is laid out alone at 900 px, light theme, without its caption (captions live in
the Markdown text), screenshotted by headless Edge at 2x and cropped to the panel.
"""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SITE, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
NAMES = ["public_sand", "two_magnifications", "resolution_ruler", "pixel_vs_mm", "pipeline", "ablation",
         "stone_zoom_levels", "private_predictions", "held_out_soils", "public_three", "private_scores"]

page = (SITE / "index.html").read_text(encoding="utf-8")
head = page[: page.index("</head>")]
figs = re.findall(r'<figure class="fig.*?</figure>', page, re.S)
assert len(figs) == len(NAMES), len(figs)
extra = ("<style>html,body{background:#fff}body{margin:0;padding:14px;width:900px}"
         ".fig figcaption{display:none}.figbody{padding-bottom:14px}</style>")
profile = OUT / "_edge_profile"
for k, (name, f) in enumerate(zip(NAMES, figs), 1):
    tmp = SITE / f"_fig{k:02d}.html"
    tmp.write_text(head.replace('<html lang="en">', '<html lang="en" data-theme="light">') + extra
                   + "</head><body>" + f + "</body></html>", encoding="utf-8")
    raw = OUT / f"_raw{k:02d}.png"
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--user-data-dir={profile}", "--window-size=940,1500", "--virtual-time-budget=7000",
                    f"--screenshot={raw}", tmp.as_uri()], check=True, capture_output=True, timeout=120)
    im = Image.open(raw).convert("RGB")
    a = np.asarray(im).astype(int)
    ink = np.abs(a - 255).sum(2) > 6
    ys, xs = np.where(ink.any(1))[0], np.where(ink.any(0))[0]
    im = im.crop((max(xs[0] - 8, 0), max(ys[0] - 8, 0), min(xs[-1] + 9, im.width), min(ys[-1] + 9, im.height)))
    dst = OUT / f"fig{k:02d}_{name}.png"
    im.save(dst, optimize=True)
    raw.unlink()
    tmp.unlink()
    print(dst.name, im.size, dst.stat().st_size // 1024, "KB", flush=True)
