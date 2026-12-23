# DefectLens 🔍

**Industrial Visual Anomaly Detection and Inspection System**

## 1. Project Overview

DefectLens is a computer vision-based industrial anomaly detection system designed to identify and localise defects in product images.

The project aims to develop an automated visual inspection pipeline that learns the appearance of normal products and detects deviations that may indicate manufacturing defects.

The initial implementation focuses on the bottle category from the MVTec Anomaly Detection (MVTec AD) dataset.

The proposed system uses a CNN-based convolutional autoencoder to reconstruct normal product images and identify anomalies through reconstruction errors.

## 2. Problem Statement

Traditional industrial quality inspection often relies on manual visual examination, which can be time-consuming and inconsistent.

Small scratches, broken regions and surface contamination may be overlooked during manual inspection.

DefectLens aims to address this problem by developing an automated visual anomaly detection system capable of:

- Identifying defective products.
- Detecting deviations from normal product appearance.
- Localising potential defects using anomaly heatmaps.
- Evaluating detection and localisation performance.

## 3. Objectives

- Develop a computer vision-based anomaly detection system.
- Train a CNN-based autoencoder using normal product images.
- Detect anomalous regions through reconstruction errors.
- Generate heatmaps to visualise potential defect locations.
- Evaluate performance using image-level and pixel-level metrics.
- Develop an interactive interface for visual inspection.
- Maintain a modular, testable and reproducible project structure.

## 4. Dataset

### 4.1 Dataset Source

The project uses the **MVTec Anomaly Detection (MVTec AD)** dataset.

Official dataset page: https://www.mvtec.com/company/research/datasets/mvtec-ad

The initial implementation uses the `bottle` category.

The dataset contains normal training images, normal and defective test images, and ground-truth segmentation masks for defective test images.

### 4.2 Dataset Structure

The bottle dataset contains the following categories:

| Category | Description |
|---|---|
| `good` | Normal bottles without defects |
| `broken_small` | Bottles with smaller broken or damaged regions |
| `broken_large` | Bottles with larger broken or damaged regions |
| `contamination` | Bottles containing foreign material or surface contamination |

The original dataset is organised as follows:

```text
bottle/
├── train/
│   └── good/
│
├── test/
│   ├── good/
│   ├── broken_small/
│   ├── broken_large/
│   └── contamination/
│
└── ground_truth/
    ├── broken_small/
    ├── broken_large/
    └── contamination/
```

### 4.3 Dataset Statistics

| Dataset split | Category | Number of images |
|---|---|---:|
| Training | Good | 209 |
| Testing | Good | 20 |
| Testing | Broken small | 22 |
| Testing | Broken large | 20 |
| Testing | Contamination | 21 |
| Ground truth | Broken small | 22 |
| Ground truth | Broken large | 20 |
| Ground truth | Contamination | 21 |
| **Total** | | **355** |

The dataset contains:

- 209 normal training images.
- 83 test images.
- 63 ground-truth segmentation masks.
- 355 PNG files across the original dataset splits.

## 5. Exploratory Data Analysis

### 5.1 Image Properties

The training images were inspected to verify their dimensions, colour modes and file formats.

The following properties were observed across all 209 normal training images:

| Property | Observation |
|---|---|
| Image dimensions | 900 × 900 pixels |
| Colour mode | RGB |
| File format | PNG |
| Number of channels | 3 |

All inspected training images had consistent dimensions, colour modes and formats.

### 5.2 Visual Inspection of Defect Categories

The defect categories were visually inspected using image visualisations and contact sheets.

The inspection focused on:

- Understanding the appearance of different defect types.
- Comparing the size and distribution of defective regions.
- Identifying smaller defects that could be affected by image resizing.
- Understanding the relationship between defective images and their ground-truth masks.

### 5.3 Ground-Truth Mask Analysis

Ground-truth masks were inspected to understand how defective pixels are annotated.

The masks identify defective regions, allowing the system's predicted anomaly maps to be compared against the actual defect locations.

Connected-component analysis was performed using OpenCV to identify separate defective regions and measure their pixel areas.

The following observations were recorded:

| Category | Masks | Average defect coverage | Smallest connected region |
|---|---:|---:|---:|
| Broken small | 22 | 3.07% | 196 pixels |
| Broken large | 20 | 11.70% | 33,132 pixels |
| Contamination | 21 | 8.49% | 3,522 pixels |

Defect coverage represents the percentage of pixels marked as defective in each ground-truth mask.

The analysis showed that `broken_small` contained the smallest connected defect regions, while `broken_large` generally contained substantially larger defective regions.

The contamination category showed variation in defect coverage across images.

### 5.4 Input Resolution Selection

The original images have a resolution of 900 × 900 pixels.

Before selecting the preprocessing resolution, multiple options were considered:

| Resolution | Pixels per image | Considerations |
|---|---:|---|
| 128 × 128 | 16,384 | Lower computational requirements but greater risk of losing small defect details |
| 256 × 256 | 65,536 | Balance between spatial detail and computational efficiency |
| 512 × 512 | 262,144 | Preserves more spatial detail but requires greater computational resources |

The resolution decision involved the following steps:

1. Initially inspected the `broken_large` images to understand the general appearance of defects.
2. Examined `broken_small` images to investigate whether smaller defects could be lost during resizing.
3. Visually inspected individual defective images and their corresponding ground-truth masks.
4. Measured the dimensions and areas of individual connected defect regions.
5. Analysed all ground-truth masks across `broken_small`, `broken_large` and `contamination`.
6. Compared the smallest connected defect regions and their approximate representation at different resolutions.

The smallest connected component identified in the `broken_small` category had an original area of 196 pixels.

Its approximate area-equivalent representation after resizing would be:

- 512 × 512: approximately 63 pixels.
- 256 × 256: approximately 16 pixels.
- 128 × 128: approximately 4 pixels.

These values are estimates based on the square of the resizing scale factor.

**Final decision: 256 × 256 pixels.**

The 256 × 256 resolution was selected because it offers a balance between computational efficiency and the preservation of relevant defect information.

Although some small connected regions may lose spatial detail, they represent a relatively small portion of the inspected defect regions. The larger defects across the three categories are expected to retain sufficient spatial representation.

The 512 × 512 resolution was not selected for the initial implementation because it requires four times as many pixels as 256 × 256, increasing computational and memory requirements.

The impact of this decision will be evaluated further through model performance and pixel-level localisation metrics.

## 6. Data Preprocessing

Preprocessing was implemented in:

`src/defectlens/preprocessing.py`

The original dataset was preserved, and the resized dataset was stored separately under `data/processed/bottle/`.

### 6.1 Image Resizing

All training and testing images were resized from 900 × 900 to 256 × 256 pixels.

Bilinear interpolation was used for image resizing.

### 6.2 Ground-Truth Mask Resizing

Ground-truth masks were resized to 256 × 256 pixels using nearest-neighbour interpolation.

Nearest-neighbour interpolation was selected to preserve the discrete mask labels without introducing artificial intermediate pixel values.

### 6.3 Preprocessing Verification

The preprocessing pipeline was executed and verified.

| Verification | Result |
|---|---|
| Total processed PNG files | 355 |
| Target dimensions | 256 × 256 |
| Files with incorrect dimensions | 0 |
| Ground-truth mask values | 0 and 255 |
| Original dataset preserved | Yes |

All processed images and masks passed the dimension verification.

## 7. Proposed Model Architecture

The initial anomaly detection approach will use a **CNN-based convolutional autoencoder**.

The model is intended to learn the visual characteristics of normal bottle images.

The proposed workflow is:

1. **Input:** A normal bottle image resized to 256 × 256.
2. **Encoder:** Convolutional layers extract visual features and compress the image representation.
3. **Decoder:** Reconstructs the input image from the compressed representation.
4. **Reconstruction comparison:** The original image is compared with the reconstructed image.
5. **Anomaly detection:** Reconstruction errors are used to identify potential defective regions.
6. **Visualisation:** An anomaly heatmap highlights regions with higher reconstruction errors.

The model will initially be trained using normal training images.

The ground-truth masks will be used for evaluating defect localisation rather than as training targets for the initial normal-only autoencoder.

## 8. Evaluation Metrics

The following metrics are planned for evaluating the anomaly detection system:

| Metric | Purpose |
|---|---|
| Image-level AUROC | Measures the ability to distinguish normal and anomalous images |
| Pixel-level AUROC | Measures the ability to distinguish defective pixels from normal pixels |
| AUPRO | Evaluates the quality of anomaly localisation across defect regions |

Actual evaluation results will be added after model implementation and testing.

## 9. Project Structure

```text
DefectLens/
│
├── app/
│
├── artifacts/
│
├── checkpoints/
│
├── data/
│   ├── raw/
│   │   └── bottle/
│   │
│   └── processed/
│       └── bottle/
│
├── docs/
│
├── notebooks/
│
├── src/
│   └── defectlens/
│       ├── __init__.py
│       ├── dataset.py
│       ├── evaluation.py
│       ├── preprocessing.py
│       ├── visualize.py
│       │
│       └── models/
│           ├── __init__.py
│           └── autoencoder.py
│
├── tests/
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 10. Installation and Setup

### Clone the repository

```bash
git clone https://github.com/vaishnavii-25/DefectLens.git
cd DefectLens
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows Git Bash:

```bash
source .venv/Scripts/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run preprocessing

After placing the MVTec AD bottle dataset under `data/raw/bottle/`, execute:

```bash
python src/defectlens/preprocessing.py
```

The processed images and masks will be saved under:

```text
data/processed/bottle/
```

## 11. Results

The initial dataset exploration and preprocessing phase has been completed.

Completed work includes:

- Dataset acquisition and organisation.
- Image-property inspection.
- Visual exploration of defect categories.
- Quantitative ground-truth mask
