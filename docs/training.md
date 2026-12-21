# Training details

[Back to PGTU](../README.md)

## Default settings

| Setting | VOC | Cityscapes |
|---|---|---|
| Classes | 21 | 19 |
| Epochs | 60 | 180 |
| Crop | 518 × 518 | 798 × 798 |
| Labeled + unlabeled per update | 16 + 16 | 8 + 8 |
| Supervised loss | Cross-entropy | OHEM cross-entropy |
| Subset A / B before supplementation | 32 / 48 | 16 / 24 |
| Validation | Original resolution with patch alignment | 798 × 798 sliding windows |

## Teacher updates

1. [Student and teacher](../train_pgtu.py) use DINOv2-S and DPT. AdamW starts at 5e-6 for the encoder and 2e-4 for the decoder with polynomial decay of power 0.9. The supervised loss has weight 1/2. Each strong view has weight 1/4. The pseudo-label confidence threshold is 0.95.
2. [DTSC](../dtsc.py) calibrates encoder and decoder displacement with ten 50-step windows over the final 500 steps of the five warm-up epochs. It collects ten snapshots over the final 200 warm-up steps. The first normalized displacement of at least 0.7 triggers screening. Each trigger resets the reference even when screening fails.
3. [AFS](../afs.py) initializes four anchors at the first trigger. The initialization set uses the first three labeled batches of epoch five. After removing duplicates, the sampler adds images to cover the 20 foreground classes on VOC or all 19 classes on Cityscapes.
4. At the start of each cycle, DTSC uses the sampler seed to identify the first five labeled batches without consuming them. A uses the first two batches and B uses the next three. This lets screening start as early as the first update of the cycle. Missing classes are supplemented from outside both subsets when possible. A screens the new snapshot against the worst anchor. [Equal-weight fusion](../anchor_fusion.py) enumerates six pairs, four triples and one quadruple. Up to three candidates that beat the current target on A advance to B. Both anchors and target change only on strict improvement on B.
5. The teacher stays fixed between warm-up and the first trigger. The selected target takes effect at the next step with EMA coefficient 0.996. Only the separate validation loader measures mIoU.

## Tracking a run

Each run writes to `runs/<split>/seed_<seed>/`. The trainer records the teacher's validation mIoU under `eval/mIoU_ema` in TensorBoard. The final `status.json` contains the best teacher score in `previous_best_ema`. The `afs_events/` and `subset_events/` directories record fusion decisions and sampling.

Use a separate seed for each independent run. To resume, keep the same code, configuration, seed, split files and labeled masks. The launcher checks the saved class counts and the trainer checks the split fingerprints. Resume only from trusted checkpoints.

## Comparing validation logs

The [comparison tool](../tools/compare_baseline.py) reads two completed logs with one `MeanIoU: ..., EMA: ...` entry per epoch. Use matching splits, batch sizes and epoch schedules. For VOC with 366 labeled images, each epoch has 638 updates.

```bash
python tools/compare_baseline.py baseline.log pgtu.log comparison.csv --steps-per-epoch 638
```

The CSV reports per-epoch differences at the precision printed in the logs. For the best teacher score, use the `mIoU_ema` field in `best_ema.pth`. Checkpoint metadata uses zero-based epoch indices, while milestone filenames count from one.

## Tests

Run these commands from the repository root after installing the dependencies.

```bash
python -m unittest discover
python -m tests.ddp_check
python -m tests.check_training_cpu voc_366
python -m tests.check_training_cpu cityscapes_1488
```

The two-process Gloo check compares teacher parameters and selection decisions across CPU ranks. The synthetic training checks compare student and teacher parameters after continuous and resumed training. These tests use a small network and synthetic inputs. To measure segmentation accuracy, run the full experiments with the corresponding datasets.
