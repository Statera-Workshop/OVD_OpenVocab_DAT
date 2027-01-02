# OVD_OpenVocab_DAT

**PAI-SG Phase 11 `DAT` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| DAT | `perception.detection` | supervised on base categories + the method's weak supervision | from_scratch detector with a frozen public CLIP, S budget | pass | 0.999 | 6 / 6 |

## Method

The cooperative detector labels its own regions and tunes a small part of CLIP's vision tower (layer norms and the projection, below 0.8 M parameters), followed by weight interpolation. Common part of all OVD repositories trained in this phase: a small convolutional detector from scratch (stride 8) with a 512-D region embedding compared with text embeddings of the frozen public CLIP `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`. Class-agnostic proposals are simulated (jittered object boxes and random background boxes). Reference: the TRUE boxes with a random category; minimum = reference + 0.20.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Wan & Oh, The detector teaches itself: Lightweight self-supervised adaptation for open-vocabulary object detection, arXiv 2605.03642, 2026

## Results

Data: synthetic images (192x192) with 2-6 coloured shapes, 8 colours x 6 shapes = 48 categories: 32 base categories with boxes, 16 novel colour-shape pairs that appear in the 4,000 training images without any label; 500 fixed test images.

Value: AP50 of the 16 novel categories.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `ov_dat` | 0.999 | 0.008 | 0.208 | 1.004 -> 0.442 | pass |
| 778 | `ov_dat_s778` | 0.987 | 0.008 | 0.208 | 1.003 -> 0.446 | pass |
| 779 | `ov_dat_s779` | 0.984 | 0.008 | 0.208 | 1.004 -> 0.446 | pass |
| 780 | `ov_dat_s780` | 0.986 | 0.008 | 0.208 | 1.003 -> 0.442 | pass |
| 781 | `ov_dat_s781` | 0.987 | 0.008 | 0.208 | 1.003 -> 0.440 | pass |
| 782 | `ov_dat_s782` | 0.987 | 0.008 | 0.208 | 1.003 -> 0.441 | pass |

All 6 finished seeds: mean 0.988, range 0.984 - 0.999 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| params | 4837702 |
| bs | 32 |
| images | 4000 |
| ap50_base | 0.9997 |
| simple_reference | 0.0083 |
| steps_total | 16077 |
| train_min | 9.1 |
| peak_vram_gb | 2.1 |

</details>

Simple graphics with clean categories. This says nothing about OV-COCO or OV-LVIS. Novel objects are visible (unlabelled) in the training images, as in the usual OV-COCO protocol, and the simulated proposals cover them.

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `ov_dat_model.pth` (19.4 MB), SHA-256 `d87078722f88b300f16ae7d2c7c343edb599fac9671306e0e9dc282f5c3f0088`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_ovd.py --model dat --name ov_dat
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
