# Reading a sieve curve in pixels

10th place of 1,071 teams (private score 9.56) in the Kaggle competition
[Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos) (2026).

**In one line:** a CNN looks at a photo of soil in a tray and answers "what share of this soil is
finer than *d* pixels?"; the photo's known scale then turns pixels into millimetres.

The full story, with all figures, is in [WRITEUP.md](WRITEUP.md).

![The public test sand: model against lab](figures/fig01_public_sand.png)

## Why pixels

- The training photos were shrunk to about 4.6 px/mm. The test photos are full-size phone shots at
  13.9 and 19.5 px/mm. A grain of medium sand is one pixel in the first and six in the second.
- A curve predicted in pixel units is valid at any zoom, so every training crop can be zoomed at
  random with its label shifted to match. The network learns to measure grains, not to remember trays.
- Two open datasets with lab curves and a known scale supply sharp photos of sand and gravel:
  Photogranulometry v1.0 (311 soils) and SandSnap (116 beach sands).

![The same sand at three zoom levels](figures/fig04_pixel_vs_mm.png)

## What is here

| Path | Contents |
|---|---|
| `code/honest/train.py` | The network (ConvNeXt, pixel-domain head A, millimetre head B), 6-fold training, per-zoom predictions |
| `code/honest/fuse.py` | Merges zoom levels and folds into 11-point curves; scores held-out soils; writes submissions |
| `code/honest/prep_local.py` | Stages the competition photos and the full training curves |
| `code/honest/pg_fetch.py`, `prep_ext.py`, `fetch_ext.sh` | Download and prepare the external datasets |
| `code/honest/hades_*.sh` | Launch, status and export helpers for the training machine (paths are specific to it) |
| `code/honest/writeup/` | Builds the write-up page and its figures from saved predictions |
| `code/common.py` | Metric, support points, photo-to-sample mapping |
| `submissions/` | The four image-only files we submitted, with their scores below |
| `figures/` | Figures of the write-up |

More detail on the method and on validation: [code/honest/README.md](code/honest/README.md).

## Scores

| File | Private | Public |
|---|---|---|
| `sub_honest_v2_auto.csv` (final, best of two) | **9.559** | 42.109 |
| `sub_honest_v2_zoom.csv` (final, second file) | 10.377 | 48.277 |
| `sub_honest_v1_auto_shift.csv` | 9.683 | 43.686 |
| `sub_honest_v1_zoom.csv` | 11.353 | 50.318 |

Only the seven private soils count for the final ranking. The public score is dominated by two
coarse soils that this method reads badly; see section 6 of the write-up.

## Reproduce

Data is not included. You need:

- the competition data, unpacked to `soil-grain-size-from-photos/` at the repository root;
- the hosts' public sieve curves of the training soils
  ([Zenodo 10.5281/zenodo.14725633](https://doi.org/10.5281/zenodo.14725633)), one `<sample>.csv` per soil in `external/`;
- [Photogranulometry v1.0](https://doi.org/10.20383/103.01316) and
  [SandSnap](https://doi.org/10.5281/zenodo.7063226), fetched by the scripts below.

```
pip install -r requirements.txt
cd code/honest

python prep_local.py STAGE_DIR                                # competition photos + curves

bash   fetch_ext.sh get 7063226 sandsnap                      # SandSnap
python pg_fetch.py  --root EXT/pg --per_state 3 --workers 6    # Photogranulometry subset
python prep_ext.py  --ext EXT

python train.py --data STAGE_DIR --out RUNS --ext EXT --tag cv2 --steps 3000
python train.py --data STAGE_DIR --out RUNS --ext EXT --tag cv3 --steps 4000 \
                --src_w comp:0.3,pg:0.5,sandsnap:0.2
python train.py --data STAGE_DIR --out RUNS --ext EXT --tag cv4 --steps 4000 \
                --src_w comp:0.3,pg:0.5,sandsnap:0.2 --arch convnext_small.in12k_ft_in1k --seed 1

python fuse.py RUNS/cv2 RUNS/cv3 RUNS/cv4 --write "F1 zoom;F2 auto"
```

One 10 GB GPU is enough; a six-fold run takes 1 to 2 hours on an RTX 3080. The shell helpers were
written for one machine and contain its paths; edit the variables at the top before using them.
`cv2` was trained when only one Photogranulometry photo per soil and moisture state had been
downloaded, so an exact rerun of it needs `--per_state 1` first.

## Disclosures

- The submitted files are image-only. They contain no output of the hosts' GRAI3 model or demo, no
  curve digitised from a paper, and no value obtained by probing the leaderboard.
- We knew the three public test curves from leaderboard probing early in the competition, which we
  reported in the [competition forum](https://www.kaggle.com/competitions/soil-grain-size-from-photos/discussion/743097).
  They are in `fuse.py` and serve one purpose: scoring a candidate file locally, which returns the
  number the public leaderboard would. They were never training labels.
- One rule came from that feedback: the three points below 0.063 mm are set to 0 on test soils.

## Data credits

- Competition data and training-soil sieve curves: the competition hosts.
- Photogranulometry v1.0, École de technologie supérieure, Montréal. DOI 10.20383/103.01316, CC BY 4.0.
- SandSnap, US Army Corps of Engineers. Zenodo 7063226, CC BY 4.0.

## Licence

MIT for the code and write-up; see [LICENSE](LICENSE) for the note on the photo excerpts in `figures/`.
