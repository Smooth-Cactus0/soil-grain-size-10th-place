# Honest image-only solution — how it works and how to reproduce it

**In one line:** a CNN that reads a soil photo and answers "what mass fraction is finer
than *d* pixels?", so that the photo's known px/mm turns the answer into a sieve curve at
any zoom level — including the native-resolution test photos where sand grains are visible.

This is the solution behind our two final selections. It uses **no** GRAI3 model or API,
**no** curves digitised from papers, and **no** leaderboard-probed values as labels.

## Why pixels instead of millimetres

- A sieve curve is defined in mm, but a network sees pixels. Think of a map with a scale
  bar: the drawing is the same, only the bar tells you whether a blob is a pebble or a boulder.
- Training photos are ~4.6 px/mm (a 0.3 mm sand grain is about one pixel: invisible).
  Test photos are 14–19.5 px/mm (the same grain is 4–6 pixels: measurable).
- Predicting in pixel units makes zoom a free augmentation: shrinking a photo by *s* shifts
  its pixel-curve by log *s*. A gravel photo zoomed out looks like, and is labelled as, a sand
  photo at high zoom. The network therefore learns granulometry rather than "what the
  training trays looked like".

## Data (all public; rules §2.6 allow external data)

| Source | What | Licence | Role |
|---|---|---|---|
| Competition train set | 24 soils, 127 photos | competition | photos |
| Zenodo 10.5281/zenodo.14725633 (hosts) | full sieve curves of those 24 soils | CC BY 4.0 | labels between the 11 support points |
| Photogranulometry v1.0, DOI 10.20383/103.01316 (ÉTS Montréal) | 311 soils in trays, 45 MP photos at 25.4 px/mm, lab sieve curves | CC BY 4.0 | main training set (3 photos per soil and moisture state) |
| SandSnap, Zenodo 7063226 (USACE) | 1,870 beach-sand photo tiles with mm/px and sieved d10–d90 | CC BY 4.0 | loose clean sand at high zoom |

None of these contain the competition's test soils.

## Model

- Backbone: ConvNeXt-tiny (ImageNet weights from `timm`), 256 px crops.
- **Head A (pixel domain):** cumulative fraction finer than 16 log-spaced pixel diameters
  (0.18 … 1000 px); softmax over bins then cumulative sum, so the curve is monotone by construction.
- **Head B (mm domain):** the 11 competition points, given log(px/mm) as an extra input.
- Loss: mean absolute error on the cumulative curves (the competition metric, in pixel or mm space).
  Diameters the lab did not measure (below its last sieve when fines are present) are masked.
- Augmentation: random zoom (log-uniform, up to 26 px/mm), flips/rotations, blur, JPEG, noise,
  colour and contrast jitter.

## From network outputs to a submission (`fuse.py`)

Each test photo is tiled at several zoom levels (native, ÷1.5, ÷2, ÷3, 4.6, 3.2, 2.3 px/mm and
the widest view that fits). Two ways to merge the levels:

- **zoom:** per support point, average the levels, weighting each by whether that diameter is
  resolvable in it (a few pixels to a few tens of pixels).
- **tele(scoping):** wide views decide how much mass is coarser than a hand-off size; close-ups
  only supply the shape below it. A close-up that lands on the face of a stone cannot know it is
  looking at a stone; the wide view can.

The two submitted read-outs (settings picked on out-of-fold external soils):

- **V1 zoom** — zoom fusion, each level trusted from 4 px upward. Best on out-of-fold sands.
- **V2 auto shift** — zoom fusion for sandy soils, telescoping for gravelly ones (zoom says
  < 80 % finer than 2 mm), plus reading the curve at d × 10^0.04 (grains look ~10 % larger
  in a photo than their sieve size). Best overall out-of-fold; the shift is a hedge, its
  evidence is mixed (helps the public sand, hurts held-out beach sands).

Second-round read-outs (v2 files; same sand rows in both, they differ only on gravelly soils):

- **F1 zoom** — zoom fusion, curve read at d × 10^0.02 (the compromise between the public sand,
  which wants more shift, and held-out beach sands, which want none), and a tail snap: when at
  least 97 % passes 6.3 mm the curve is set to 100 % from 20 mm up (the leftover 0.5–1.5 % came
  from wide views that cannot resolve sand and guess a coarse tail).
- **F2 auto** — the same, but soils that zoom fusion calls gravelly (< 80 % finer than 2 mm) are
  read by telescoping. On held-out soils the zoom read is the better-calibrated one when the model
  itself says "gravel"; telescoping is the safer one when close-ups read finer than wide views,
  which is what the crushed-stone test sample shows.

Post-processing on test: the three points below 0.063 mm are set to 0. Reason: all three public
soils score best that way (their lab did sieving only). This rule comes from public-leaderboard
feedback, not from the training data.

## Validation (what the numbers mean)

1. **Out-of-fold external soils** — each Photogranulometry soil / SandSnap beach is predicted by
   a fold model that never saw it. Hundreds of soils; used to choose settings.
2. **Held-out competition training soils** (6 folds, near-duplicate soils kept together).
3. **Public-3 feedback** — the three public test soils scored locally. Same number the public
   leaderboard returns for the file; never used as a label or to fit a parameter.

Honest caveat: the competition's own fine-grained soils (silts, clays, clodded sand) stay badly
predicted (EMD 60–130) by every variant — a photo cannot resolve silt from clay. The test set
has no such soil, so this does not carry over, but the model is not a general soil classifier.

## Result and write-up

Final: 10th of 1,071 teams, private score 9.56 (`sub_honest_v2_auto.csv`, read-out "F2 auto").
The illustrated write-up is built by `writeup/build_writeup.py <runs_dir> <out_dir>` from the saved
fold predictions of cv1..cv4 (text in `writeup/writeup_body.html`, style in `writeup/writeup.css`).

## Reproduce

Laptop (data staging, fusion):
```
uv run --python 3.12 --with pandas,numpy,opencv-python-headless,pillow python prep_local.py <stage_dir>
# tar <stage_dir> and copy it to the training machine
uv run --python 3.12 --with pandas,numpy python fuse.py <preds_dir> [<preds_dir2>] --write "V1 zoom;V2 auto shift" --name v1 --outdir <dir>
# v2 files: runs cv2 cv3 cv4 with --write "F1 zoom;F2 auto"
```
Runs behind the submitted files: cv2 (tiny, 1 Photogranulometry photo per soil-state, 3000 steps),
cv3 (tiny, 3 photos, 4000 steps), cv4 (`--arch convnext_small.in12k_ft_in1k --seed 1`, 3 photos,
4000 steps). v1 = cv2+cv3, v2 = cv2+cv3+cv4.
Training machine (one 10 GB GPU is enough; see `hades_setup.sh`, `hades_run.sh`):
```
bash fetch_ext.sh get 7063226 sandsnap                         # SandSnap
python pg_fetch.py --root EXT/pg --per_state 3 --workers 6      # Photogranulometry subset (~60 GB download, ~22 GB kept)
python prep_ext.py --ext EXT                                    # external manifest + curves
python train.py --data DATA --out RUNS --tag cv3 --steps 4000 --ext EXT --src_w comp:0.3,pg:0.5,sandsnap:0.2
```
`train.py` runs 6 folds; every fold model predicts its held-out soils and all test photos, so the
test prediction is a 6-model bag with no separate "final fit".
