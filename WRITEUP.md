# 10th place (private 9.56): reading the sieve curve in pixels

*Solution write-up for the Kaggle competition "Predicting Soil Grain Size Distributions from Images" (2026).*

Our model looks at a photo of soil in a tray and answers one question: what share of this soil is finer than *d* pixels? The scale of the photo then turns pixels into millimetres. That change of units let 24 blurry training soils and 427 borrowed ones teach a model to read sharp phone photos of a kind it had never trained on.

**Final rank 10 of 1,071 · private score 9.56 · photos only · about 4 hours of training on one 10 GB GPU**

![Fig. 1](figures/fig01_public_sand.png)

*Fig. 1. The public test sand, HPC_Airbus BS6-3. The header row is the one printed on lab grain-size sheets. The score is the shaded area between the two curves on this log axis. A perfect prediction scores 0; guessing one typical curve for every soil scores about 90 on the public soils.*

## 1. The task in one minute

**A sieve curve says, for every grain size, what percentage of a soil is finer.** A lab measures it by shaking the soil through a stack of sieves and weighing what each one holds back. The competition asks for 11 points of that curve, from 0.002 mm (clay) to 200 mm (cobbles), using nothing but photos of the soil spread in a tray.

The score is the area between the predicted curve and the lab curve on a log axis, as in Fig. 1. Lower is better.

There are 24 training soils (127 photos) and 10 test soils (35 photos). Three test soils feed the public leaderboard. The other seven decide the final ranking: six sands and one crushed stone.

## 2. The trap: two magnifications

Every photo comes with its scale in pixels per millimetre (px/mm). The training photos were shrunk to about 4.6 px/mm before release. The test photos are full-size iPhone shots at 13.9 and 19.5 px/mm.

At 4.6 px/mm a grain of medium sand, 0.3 mm across, covers about one pixel. It cannot be seen. At 19.5 px/mm the same grain covers six pixels and can be measured.

![Fig. 2](figures/fig02_two_magnifications.png)

*Fig. 2. Left, a patch of a test photo. Right, the same patch at the resolution of the training photos; each square is one pixel. The grains that make up most of this soil are smaller than a pixel.*

![Fig. 3](figures/fig03_resolution_ruler.png)

*Fig. 3. Solid bars start where a grain is 4 pixels wide, about the smallest size a network can measure. The pale part is 1 to 4 pixels: visible as texture only. The shaded column is where the test sands hold most of their mass. Training photos cannot show it.*

So a model trained on the competition photos learns what trays look like at one magnification, and the test set asks about another. Trained that way, ours scored 40 on the public sand. A good score is below 10.

## 3. The idea: measure in pixels, convert afterwards

A sieve curve is defined in millimetres, but a network only sees pixels. Think of a map with the scale bar torn off: the drawing is the same whether a blob is a pebble or a boulder. Only the scale bar tells you which.

So the network's main output is a curve in pixel units: the share of mass finer than 16 sizes, from 0.18 to 1,000 pixels. Dividing those sizes by the photo's px/mm gives millimetres.

**This turns zoom into free training data.** Shrink a photo to half size and its pixel curve slides half a step to the left. Every training crop gets a random zoom and a label shifted to match. A gravel photo zoomed out looks like a sand photo zoomed in, and is labelled like one. The network has to measure grains; it cannot get by on remembering trays.

![Fig. 4](figures/fig04_pixel_vs_mm.png)

*Fig. 4. Real model output for the public sand. Left: in pixel units the curve slides left each time the photo is shrunk. Right: divide by each view's px/mm and the three curves agree with each other and with the lab. Solid lines mark the sizes each view can measure (4 to 40 px); the thin lines outside that range are guesses.*

**Limit.** A single view only measures sizes between about 4 and 40 pixels. Smaller grains blur into texture and larger ones do not fit in the crop. No view covers a whole curve, so the views have to be merged. Section 5 covers how.

### The model

- **Backbone:** ConvNeXt with ImageNet weights from `timm`, on 256 px crops. Two runs use the tiny size and one the small size; each run is six fold models, 18 in all.
- **Head A, in pixels:** a softmax over 17 size bins, summed up into a curve. The curve can only rise, by construction.
- **Head B, in millimetres:** the 11 competition points, given the px/mm as an extra input. It is used only for sizes below half a pixel, which no view can see.
- **Loss:** the mean absolute gap between predicted and lab curve, which is the competition score itself. Sizes the lab did not measure are left out of the loss.
- **Augmentation:** random zoom up to 26 px/mm, flips and rotations, blur, JPEG compression, noise, colour and contrast changes.

![Fig. 5](figures/fig05_pipeline.png)

*Fig. 5. Head A carries the method. Head B only fills in sizes smaller than half a pixel, which no view can see.*

## 4. Borrowed soils

Twenty-four soils cannot teach a network how grains look, and none of them is sharp enough to show sand. The rules allow public external data, so we added two open datasets that come with lab curves and a known scale. Neither contains the test soils.

| Source | What it holds | What it gave us | Licence |
|---|---|---|---|
| Competition training set (24 soils, 127 photos) | Tray photos at 4.6 px/mm with 11-point curves | The hosts' cameras, trays and lighting | competition |
| Hosts' Zenodo record, 10.5281/zenodo.14725633 | Full sieve curves of the same 24 soils | Labels between the 11 points, needed once curves slide along the axis | CC BY 4.0 |
| Photogranulometry v1.0, ÉTS Montréal, 10.20383/103.01316 | 311 soils in trays, 45-megapixel photos at 25.4 px/mm, lab sieve curves | The main training set: sharp photos of sands, gravels and mixtures. We used 3 photos per soil and moisture state. | CC BY 4.0 |
| SandSnap, US Army Corps of Engineers, Zenodo 7063226 | 1,870 close-ups of 116 beach sands with scale and sieved percentiles | Clean, loose sand at high zoom | CC BY 4.0 |

![Fig. 6](figures/fig06_ablation.png)

*Fig. 6. Score for HPC_Airbus BS6-3 (lower is better). Borrowed soils account for almost all of the gain. For scale, the hosts' published GRAI3 model scores 7.4 on this soil through its public demo.*

The borrowed soils took the public sand from 40 to 5.6. More photos per soil, a second and a third run and a larger backbone brought it to 4.7. The last step, to 4.0, changes only how the outputs are read.

## 5. Merging the zoom levels

Each test photo is tiled at up to nine zoom levels, from full size down to the widest view that still fills a crop. We merge the levels in one of two ways.

- **Zoom average.** For each grain size, average the levels in which that size is 4 to 40 pixels across. This asks: who can see this size clearly?
- **Telescoping.** Wide views decide how much of the soil is coarser than a hand-off size. Closer views only fill in the shape of the curve below it. This asks: who is entitled to an opinion on the big stones?

The difference matters for stony soils. A close-up that lands on the face of a stone sees fine speckle. It cannot know it is looking at a stone. The wide view can.

![Fig. 7](figures/fig07_stone_zoom_levels.png)

*Fig. 7. Each point is the share of soil finer than 2 mm, read from one zoom level alone. For the sand every level agrees. For the crushed stone the answer falls from 48 % in close-ups to about 14 % in the widest views. The Münster gravel shows the same slope, and its lab value sits below even the widest view.*

For sands the two methods agree, and the zoom average did slightly better on held-out sands. For the crushed stone they give different curves: 29 % finer than 2 mm by zoom average, 19 % by telescoping. Our held-out data could not settle which to trust for this one sample. Kaggle scores the better of two selected files, so we used the second file for exactly this question.

![Fig. 8](figures/fig08_private_predictions.png)

*Fig. 8. The two final files share the sand rows and disagree only on the crushed stone. The lab curves of these soils were never published, so no truth is drawn.*

### Three small rules, applied to both files

- **Size shift.** Curves are read as if grains looked about 5 % larger in a photo than the sieve they pass. The public sand wanted a larger shift and held-out beach sands wanted none; this is the middle.
- **Tail snap.** If at least 97 % passes 6.3 mm, the curve is set to 100 % from 20 mm upward. The leftover percent came from wide views that cannot resolve sand and guess a coarse tail.
- **Zero fines.** The three points below 0.063 mm are set to 0 on test soils. This rule comes from public leaderboard feedback and is explained under Disclosures.

## 6. Checking it before the deadline

With seven hidden soils and no test labels, the question was what to trust. We used three checks, in this order.

1. **Held-out borrowed soils.** Training runs in six folds. Each of the 427 borrowed soils is predicted by a model that never trained on it. All settings were chosen here.
2. **The public sand.** One soil, but from the same lab, camera and site as two of the private sands.
3. **The public leaderboard**, which two coarse soils dominate. We did not tune for it.

![Fig. 9](figures/fig09_held_out_soils.png)

*Fig. 9. Left: mean score by soil type over 427 borrowed soils, each predicted by a fold model that did not train on it. Right: predicted against lab median grain size for the 323 of them whose median the lab measured; dashed lines are a factor of two. Sands follow the diagonal. Mixed soils do not.*

Sands are read well: 8.4 for beach sands and 10.5 for Montreal sands. Soils with a wide mix of sizes are not. The worst cases are soils that are mostly gravel by weight but look sandy, because fines coat the stones and a photo only sees the surface.

![Fig. 10](figures/fig10_public_three.png)

*Fig. 10. One success and two failures. These three soils do not count for the final ranking.*

Two of the three public soils are plain failures. Audorfring is a glacial till: clods of fine soil that the model reads as gravel. Münster is cobble gravel, coarser than anything in the training data, and the model reads it far too fine. Neither counts for the final ranking, but they mark where the method stops.

Held-out sands at about 10 and the public sand at 4.0 led us to expect a private score between 6 and 10. It came out at 9.56.

## 7. Final scores

![Fig. 11](figures/fig11_private_scores.png)

*Fig. 11. Mean score over the seven private soils, as returned by Kaggle after the deadline. Lower is better.*

- **Telescoping was the right call for the stone.** The two final files share their sand rows, so the whole gap between them, 0.82, comes from the crushed stone. On that one soil telescoping was closer by 5.7 points.
- **The second round paid off.** A third run and the read-out rules moved the zoom-average file from 11.35 to 10.38.
- **For scale.** The hosts' published GRAI3 model, queried through its public demo and converted to the 11 points, scores 12.03 on the same seven soils. The winning team scored 5.36.

## 8. What did not help, and where it stops

- **Earlier photo-only attempts.** Hand-made texture features, frozen DINOv2 embeddings and curves estimated by vision language models all scored 37 to 41 in leave-one-out on the training soils.
- **A calibration model on top.** A second model trained to correct the merged curves improved held-out Montreal and beach sands by 1 to 2 points and made the public sand worse by 1 to 2.5. It was fixing a habit of the Montreal photos. We left it out.
- **Re-tuning the merge.** Changing which zoom levels to trust moved held-out scores by 0.2 at most.
- **Silts and clays.** The competition's own fine soils score 60 to 130 in cross-validation. A photo cannot tell silt from clay. The test set has no such soil, so this did not cost us, but the model is no general soil classifier.
- **Unfinished.** Three more runs, trained on 2.4 times as many Montreal photos, finished but were never evaluated or submitted.

## 9. Disclosures

- **The final files are image-only.** They contain no output of the hosts' GRAI3 model or demo, no curve digitised from a paper, and no value obtained by probing the leaderboard.
- **We knew the three public curves.** Early in the competition we worked out which three soils the public leaderboard scores, and their curves, from the scores of probe submissions. We reported this in the [competition forum](https://www.kaggle.com/competitions/soil-grain-size-from-photos/discussion/743097), and the hosts confirmed that only the seven private soils count. In this work the three curves served one purpose: scoring a candidate file locally, which returns the same number the public leaderboard would. They were never training labels.
- **One rule came from that feedback.** All three public soils have exactly 0 % below 0.063 mm, because that lab sieves only. We therefore set those three points to 0 on every test soil. It matters for the crushed stone only.
- **External data** is limited to the public, openly licensed datasets in the table above.

## 10. Reproduce it

One 10 GB GPU is enough; a six-fold run takes 1 to 2 hours on an RTX 3080.

```
# stage the competition photos and the full training curves
python prep_local.py STAGE_DIR

# external data
bash   fetch_ext.sh get 7063226 sandsnap                      # SandSnap
python pg_fetch.py  --root EXT/pg --per_state 3 --workers 6    # Photogranulometry subset
python prep_ext.py  --ext EXT                                  # one manifest, one curve file

# three runs of six folds; every fold model also predicts all test photos
# (cv2 was trained when only 1 Photogranulometry photo per soil and state had been downloaded)
python train.py --data STAGE_DIR --out RUNS --ext EXT --tag cv2 --steps 3000
python train.py --data STAGE_DIR --out RUNS --ext EXT --tag cv3 --steps 4000 \
                --src_w comp:0.3,pg:0.5,sandsnap:0.2
python train.py --data STAGE_DIR --out RUNS --ext EXT --tag cv4 --steps 4000 \
                --src_w comp:0.3,pg:0.5,sandsnap:0.2 --arch convnext_small.in12k_ft_in1k --seed 1

# merge zoom levels and folds, write the two submitted files
python fuse.py RUNS/cv2 RUNS/cv3 RUNS/cv4 --write "F1 zoom;F2 auto"
```

There is no separate final fit. Each fold model predicts the test photos, so a submission is the average of 18 models that each held out a different sixth of the soils.

Thanks to the hosts for an unusual problem, and to the teams behind Photogranulometry and SandSnap for publishing their photos with lab curves and a scale.
