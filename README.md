# PGTU

Official PyTorch implementation of **Performance-Guided Teacher Updating for Semi-Supervised Semantic Segmentation**.

PGTU evaluates combinations of student snapshots on labeled training images. It uses the selected parameters to update an exponential moving average (EMA) teacher, which supplies pseudo-labels for unlabeled images.

[![Figure 2. PGTU training framework showing student snapshot collection, anchor fusion and EMA teacher updates.](assets/framework.png)](assets/framework.png)

*Figure 2. PGTU training framework.* DTSC collects student snapshots when the normalized parameter displacement reaches the threshold. AFS screens the snapshots and their combinations on two disjoint subsets of labeled training images. The selected target guides the next EMA update.

- [Displacement-Triggered Snapshot Collection](dtsc.py) (DTSC) monitors the student encoder and decoder to decide when to collect a snapshot.
- [Anchor Fusion Selection](afs.py) (AFS) screens snapshots and compares [equal-weight combinations](anchor_fusion.py) of four anchors on two disjoint subsets of the labeled training set.

## Main results

PGTU improves on UniMatch V2-S across all nine labeling settings. The largest gain is **5.0 percentage points** on PASCAL VOC 2012 with 92 labeled images.

Scores are validation mIoU (%). Each column shows the labeled fraction and image count. Gains are absolute differences in percentage points (pp).

**Baseline source.** The UniMatch V2-S scores in both tables come from [Yang et al., UniMatch V2, IEEE TPAMI (2025)](https://doi.org/10.1109/TPAMI.2025.3528453), reference [9] in our paper. The expanded tables include the results reported by the other cited studies.

### Table 1 · PASCAL VOC 2012 (Original split)

| Method | Encoder | 1/16 (92) | 1/8 (183) | 1/4 (366) | 1/2 (732) | 1/1 (1464) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| UniMatch V2-S | DINOv2-S | 79.0 | 85.5 | 85.9 | 86.7 | 87.8 |
| **PGTU** | DINOv2-S | **84.0** | **86.1** | **87.1** | **87.5** | **88.1** |
| Gain (pp) | — | +5.0 | +0.6 | +1.2 | +0.8 | +0.3 |

<details>
<summary>Full comparison from Table 1</summary>

| Method | Venue | Encoder | 92 | 183 | 366 | 732 | 1464 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| AugSeg [10] | CVPR’23 | RN-50 | 64.2 | 72.2 | 76.2 | 77.4 | 78.8 |
| Dual Teacher [29] | NeurIPS’23 | RN-50 | 70.8 | 74.5 | 76.4 | 77.7 | 78.2 |
| UniMatch [8] | CVPR’23 | RN-50 | 71.9 | 72.5 | 76.0 | 77.4 | 78.7 |
| U²PL [13] | CVPR’22 | RN-101 | 68.0 | 69.2 | 73.7 | 76.2 | 79.5 |
| PS-MT [11] | CVPR’22 | RN-101 | 65.8 | 69.6 | 76.6 | 78.4 | 80.0 |
| Diverse CoT (3cps) [36] | ICCV’23 | RN-101† | 75.4 | 76.8 | 79.6 | 80.4 | 81.6 |
| CorrMatch [22] | CVPR’24 | RN-101 | 76.4 | 78.5 | 79.4 | 80.6 | 81.8 |
| U²PL+ [37] | IJCV’25 | RN-101 | 69.3 | 73.4 | 75.0 | 77.1 | 79.5 |
| AugSeg [10] | CVPR’23 | RN-101 | 71.1 | 75.5 | 78.8 | 80.3 | 81.4 |
| UniMatch [8] | CVPR’23 | RN-101 | 75.2 | 77.2 | 78.8 | 79.9 | 81.2 |
| AllSpark [38] | CVPR’24 | MiT-B5 | 76.1 | 78.4 | 79.8 | 80.8 | 82.1 |
| SemiVL [6] | ECCV’24 | CLIP-B | 84.0 | 85.6 | 86.0 | 86.7 | 87.3 |
| UniMatch V2-S [9] | TPAMI’25 | DINOv2-S | 79.0 | 85.5 | 85.9 | 86.7 | 87.8 |
| **PGTU** | Ours | DINOv2-S | 84.0 (+5.0) | 86.1 (+0.6) | 87.1 (+1.2) | 87.5 (+0.8) | 88.1 (+0.3) |

Columns show labeled image counts. Reference numbers follow the PGTU paper. † Diverse CoT uses heterogeneous co-training with SegFormer-B3 [39] and 321 × 321 inputs.

</details>

### Table 2 · Cityscapes

| Method | Encoder | 1/16 (186) | 1/8 (372) | 1/4 (744) | 1/2 (1488) |
| --- | --- | ---: | ---: | ---: | ---: |
| UniMatch V2-S | DINOv2-S | 80.6 | 81.9 | 82.4 | 82.6 |
| **PGTU** | DINOv2-S | **81.5** | **82.4** | **82.9** | **83.0** |
| Gain (pp) | — | +0.9 | +0.5 | +0.5 | +0.4 |

<details>
<summary>Full comparison from Table 2</summary>

| Method | Venue | Encoder | 186 | 372 | 744 | 1488 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| PS-MT [11] | CVPR’22 | RN-101 | - | 76.9 | 77.6 | 79.1 |
| Diverse CoT (3cps) [36] | ICCV’23 | RN-101† | 75.7 | 77.4 | 78.5 | - |
| Dual Teacher [29] | NeurIPS’23 | RN-101 | 76.8 | 78.4 | 79.5 | 80.5 |
| CorrMatch [22] | CVPR’24 | RN-101 | 77.3 | 78.5 | 79.4 | 80.4 |
| AugSeg [10] | CVPR’23 | RN-101 | 75.2 | 77.8 | 79.6 | 80.4 |
| UniMatch [8] | CVPR’23 | RN-101 | 76.6 | 77.9 | 79.2 | 79.5 |
| AllSpark [38] | CVPR’24 | MiT-B5 | 78.3 | 79.2 | 80.6 | 81.4 |
| SemiVL [6] | ECCV’24 | CLIP-B | 77.9 | 79.4 | 80.3 | 80.6 |
| UniMatch V2-S [9] | TPAMI’25 | DINOv2-S | 80.6 | 81.9 | 82.4 | 82.6 |
| **PGTU** | Ours | DINOv2-S | 81.5 (+0.9) | 82.4 (+0.5) | 82.9 (+0.5) | 83.0 (+0.4) |

Columns show labeled image counts. Reference numbers follow the PGTU paper. † Diverse CoT uses heterogeneous co-training with SegFormer-B3 [39] and 769 × 769 inputs. A dash marks an unreported score.

</details>

## Code coverage

This repository implements the full PGTU method and provides [nine training configurations](configs/) and [split files](splits/) for the PGTU rows in Tables 1 and 2. The comparison rows are published results. The [log comparison tool](tools/compare_baseline.py) compares existing logs offline.

The release excludes dedicated scripts for ablations, sensitivity sweeps, cross-dataset transfer, parameter perturbations and training-time analysis. Dataset images and model weights are not bundled.

## Evaluation protocol

**For both PASCAL VOC 2012 and Cityscapes, we report the highest validation mIoU achieved by the EMA teacher across all training epochs.** The trainer saves this teacher in `best_ema.pth`. If multiple epochs reach the same maximum, it keeps the latest one.

AFS scores candidates by cross-entropy over valid pixels in labeled training images. Validation images and masks are used only for evaluation and checkpoint selection.

## Installation

Run the commands below from the repository root on Linux with Python 3.10. Install a CUDA-compatible pair of PyTorch and torchvision first. The paper experiments used PyTorch 2.11.0 with CUDA 12.8 on a single 96 GB GPU.

```bash
python -m pip install -r requirements.txt
python run.py all --check
```

The check verifies the sizes and disjointness of all nine splits without loading images, weights or CUDA.

## Data and pretrained weights

Download the official [DINOv2 ViT-S/14 backbone](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) and save it as `pretrained/dinov2_small.pth`. Use the standard model without register tokens. xFormers is optional.

Use the [UniMatch V2 data layout](https://github.com/LiheYoung/UniMatch-V2). Set `data_root` in the relevant YAML file if the dataset is stored elsewhere. Relative paths start at the repository root.

```text
data/
  pascal/
    JPEGImages/
    SegmentationClass/
  cityscapes/
    leftImg8bit/{train,val}/<city>/
    gtFine/{train,val}/<city>/
pretrained/
  dinov2_small.pth
```

- **VOC** uses the Original split. The fractions refer to the 1,464 high-quality labeled images. The remaining images in the 10,582-image training pool are unlabeled. Even the 1/1 experiment uses 9,118 unlabeled images.
- **Cityscapes** uses the 2,975 training images. Prepare single-channel `*_gtFine_labelTrainIds.png` masks with train IDs 0–18. Class 0 is road. VOC class 0 is background. Both datasets use 255 for ignored pixels.
- Each manifest row contains the relative image and mask paths. Only image files are required for the unlabeled rows. Validation uses 1,449 VOC or 500 Cityscapes images.

To check the image paths and compute labeled-mask statistics before training, run

```bash
python run.py voc_366 --prepare-only
```

## Training

Each command trains a DINOv2 ViT-S/14 backbone and DPT decoder on one CUDA GPU. The default seed is 0. See the [configuration files](configs/) and [training details](docs/training.md) for hyperparameters and tests.

| Dataset | Fraction | Labeled | Unlabeled | Updates | Command |
|---|---:|---:|---:|---:|---|
| VOC | 1/16 | 92 | 10,490 | 39,300 | `python run.py voc_92` |
| VOC | 1/8 | 183 | 10,399 | 38,940 | `python run.py voc_183` |
| VOC | 1/4 | 366 | 10,216 | 38,280 | `python run.py voc_366` |
| VOC | 1/2 | 732 | 9,850 | 36,900 | `python run.py voc_732` |
| VOC | 1/1 | 1,464 | 9,118 | 34,140 | `python run.py voc_1464` |
| Cityscapes | 1/16 | 186 | 2,789 | 62,640 | `python run.py cityscapes_186` |
| Cityscapes | 1/8 | 372 | 2,603 | 58,500 | `python run.py cityscapes_372` |
| Cityscapes | 1/4 | 744 | 2,231 | 50,040 | `python run.py cityscapes_744` |
| Cityscapes | 1/2 | 1,488 | 1,487 | 33,300 | `python run.py cityscapes_1488` |

## Checkpoints and resuming

The trainer evaluates the student and teacher at the end of each epoch and writes checkpoints to `runs/<split>/seed_<seed>/`.

| File | Contents |
| --- | --- |
| `best_ema.pth` | EMA teacher selected for reporting on both datasets |
| `best.pth` | Student and teacher at the student's best validation epoch |
| `latest.pth` | Training state for resuming an interrupted run |
| `final_ema.pth` | Teacher at the end of training |
| `milestones/ema_epoch_*.pth` | Teacher at epochs 1, 5, 10, 20, 30, 40, 50 and the final epoch |

To start a run with seed 42 and resume it after an interruption, use the same split and seed in both commands.

```bash
python run.py voc_366 --seed 42
python run.py voc_366 --seed 42 --resume
```

## Acknowledgments and licensing

The implementation builds on [UniMatch V2](https://github.com/LiheYoung/UniMatch-V2) and [DINOv2](https://github.com/facebookresearch/dinov2). See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and license texts. Obtain each dataset and the pretrained weights from their respective providers.
