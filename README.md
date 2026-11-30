# MVTec AD Anomaly Detection — PaDiM baseline vs. a memory-bank (PatchCore-style) method

Machine Learning course project (Sharif University of Technology, Spring 2025) — Project 8.
Everything lives in one notebook: `anomaly_detection_project_completed.ipynb`.

## What the project does

Industrial anomaly detection on the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) dataset (15 categories). Every model is trained **only on defect-free images (`train/good`)** and must produce, for each test image:

- an **image-level anomaly score** (is this part defective?), and
- a **pixel-level anomaly map** (where is the defect?).

Two methods are implemented and compared on exactly the same test images:

| Method | Idea |
|---|---|
| **PaDiM** (baseline) | Pretrained ResNet features -> one Gaussian (mean + covariance) per spatial location -> Mahalanobis distance as anomaly score. |
| **Student method** ("PatchCore-Lite") | Pretrained ResNet features -> memory bank of normal patches (greedy k-center coreset) -> distance to the nearest normal patch as anomaly score. |

## Notebook structure

| Section | Content |
|---|---|
| 0-2 | Setup, dataset download instructions, dataset helpers |
| 3 | `MVTecDataset` + DataLoaders (224x224, ImageNet normalisation, masks resized with nearest neighbour) |
| 4 | Dataset statistics and fixed qualitative samples |
| 5 | PaDiM: feature extractor, embedding extraction, Gaussian fitting, Mahalanobis score maps, per-category runner |
| 6 | **Student method** (`StudentConfig`, `StudentMethod`, per-category run) |
| 7 | Metrics and reporting utilities |
| 8 | Run both models, tables, charts, qualitative overlays |
| 9 | PaDiM vs. Student comparison (tables, delta plots, side-by-side overlays) |
| 10 | Leaderboard scores (ImageScore, PixelScore, OverallScore) |

## What was completed

All `TODO` blocks of the template were implemented:

- **Dataset** (`MVTecDataset`): loading, transforms, length, and mask loading aligned to the resized image.
- **PaDiM**: `ResNetFeatureExtractor` (frozen backbone, returns the requested layers), `extract_embeddings`, `fit_padim_gaussian` (per-location mean and regularised inverse covariance, float64), `padim_score_maps` (batched Mahalanobis distance), and the body of `run_padim_category` (channel subsampling, upsampling to 224x224, Gaussian smoothing).
- **Metrics**: `compute_best_f1`, `balanced_accuracy`, `image_metrics` (AUROC, AP, best F1 + threshold, balanced accuracy; NaN for degenerate input), `compute_pixel_auc`, `compute_best_dice`.
- **Student method**: described below.
- **Fix in the template**: `summarize_outputs` skipped every student pixel metric, because GT masks arrive as `(1, H, W)` tensors and the code required 2-D arrays. Masks are now squeezed first, so the student's Pixel AUROC / Dice are no longer NaN.

## The student method

**`fit(train_loader)`** — uses `train/good` only:

1. Embed each image with a frozen ResNet (default `resnet18`, layers `layer2` + `layer3`), apply 3x3 average pooling for local context, and align both layers to a 28x28 grid (384-d patch descriptors).
2. Hold out a few good images (about 10%, at most 20, chosen with a fixed seed) for calibration; the rest forms the training patches.
3. Reduce the training patches to a memory bank with **greedy k-center coreset** selection (random projection to 128-d for speed; default 5% of patches, at least 2000).
4. Score the held-out good images against the bank to estimate the normal score scale (mean/std for patches and for images). Scores are returned as z-scores relative to normal data. This does not change rankings, so AUROC and AP are unaffected, but the values are comparable and interpretable.

**`predict(test_loader)`**:

- Patch score = Euclidean distance to the nearest memory-bank patch.
- Pixel map = bilinear upsampling to 224x224 + Gaussian smoothing (sigma = 4).
- Image score = maximum patch score.
- Returns `paths`, `scores`, `score_maps`, `runtime_sec` in the same order as the loader (the runtime includes fitting).

Why it differs from PaDiM: PaDiM assumes a single Gaussian per location, while the memory bank is non-parametric and can represent several normal appearances.

Main knobs (in `StudentConfig`): `backbone` (`resnet18`, `resnet34`, `wide_resnet50_2`), `coreset_ratio`, `pool_kernel`, `smooth_sigma`. `wide_resnet50_2` is usually the most accurate but needs more memory and time.

## How to run

```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn pillow jupyter
```

1. Download MVTec AD and extract it as `mvtec_anomaly_detection/` next to the notebook (it must contain `bottle/`, `cable/`, ..., `zipper/`).
2. Open the notebook and **Run All**. The device is chosen automatically (Apple MPS, CUDA, or CPU). The first run downloads the ImageNet ResNet weights.
3. Results appear in sections 8-10: per-category and overall tables, bar charts, qualitative overlays, and the leaderboard.

Notes:

- The student cell (section 6) runs all 15 categories, so expect several minutes on a laptop GPU. A GPU makes the coreset step much faster.
- Metric thresholds (best F1, best Dice) are chosen on the test split, as in the template, so they are an optimistic upper bound; AUROC and AP are threshold-free.
- All randomness is seeded (`SEED = 42`), so repeated runs give the same channel subsets, coreset and calibration split.

## Metrics

- **Image level:** AUROC, Average Precision, best F1, balanced accuracy.
- **Pixel level:** per-image Pixel AUROC and best Dice, averaged over anomalous images.
- **Summary:** macro mean over categories and micro pooled over all test images.
- **Leaderboard:** `ImageScore = mean(AUROC, AP)`, `PixelScore = mean(Pixel AUROC, Dice)`, `OverallScore = mean(ImageScore, PixelScore)`.
