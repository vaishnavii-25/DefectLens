# Dataset Exploration

## 1. Dataset Selection

DefectLens currently uses the **bottle category of the MVTec Anomaly Detection (MVTec AD) dataset**.

This category was selected as the initial experimental dataset because it provides normal training images, defective test images, and pixel-level ground-truth masks for defective samples.

The dataset allows us to investigate whether a model trained only on normal images can identify previously unseen visual defects.

## 2. Dataset Structure

The bottle dataset is organized into training, test, and ground-truth directories.

- `train/good` contains normal training images.
- `test/good` contains normal test images.
- `test/broken_small` contains bottles with small breakage defects.
- `test/broken_large` contains bottles with larger breakage defects.
- `test/contamination` contains bottles with contamination defects.
- `ground_truth` contains segmentation masks corresponding to defective test images.

## 3. Dataset Statistics

The following counts were obtained during dataset inspection.

| Category | Images |
|---|---:|
| Training — good | 209 |
| Test — good | 20 |
| Test — broken_small | 22 |
| Test — broken_large | 20 |
| Test — contamination | 21 |
| **Total test images** | **83** |

There are 63 defective test images and 20 normal test images.

The ground-truth directory contains 63 masks, corresponding to the defective test samples.

The complete dataset contains 355 PNG files when the original training images, test images, and ground-truth masks are counted.

## 4. Image Properties

The original dataset images are RGB PNG images with a resolution of 900 × 900 pixels.

The images were inspected to understand their dimensions, appearance, and suitability for the planned preprocessing pipeline.

The defect categories differ in their visual characteristics:

- **broken_small:** Small breakage regions that may occupy only a limited portion of the image.
- **broken_large:** Larger and more visually prominent breakage regions.
- **contamination:** Regions containing foreign material or visible contamination.

## 5. Ground-Truth Mask Analysis

The ground-truth masks were inspected to understand the spatial extent of defects and how much image detail might be lost during resizing.

The observed average defect coverage was:

| Defect category | Average defect coverage |
|---|---:|
| broken_small | 3.07% |
| broken_large | 11.70% |
| contamination | 8.49% |

The smallest connected defect region observed in each category was:

| Defect category | Smallest connected region |
|---|---:|
| broken_small | 196 pixels |
| broken_large | 33,132 pixels |
| contamination | 3,522 pixels |

These observations show that the `broken_small` category contains particularly small defect regions. This made preservation of fine visual details an important consideration when choosing the preprocessing resolution.

## 6. Resolution Considerations

The original images have a resolution of 900 × 900 pixels. Processing every image at its original resolution would increase computational and memory requirements.

However, resizing images too aggressively could remove small defect details.

The approximate area-equivalent size of the smallest observed `broken_small` component at different resolutions was considered:

| Resolution | Approximate component area |
|---|---:|
| 512 × 512 | 63 pixels |
| 256 × 256 | 16 pixels |
| 128 × 128 | 4 pixels |

These are approximate estimates based on scaling the original component area.

At 128 × 128, a small defect could become extremely difficult to preserve. A resolution of 256 × 256 was therefore selected as a practical compromise between retaining defect information and keeping model computation manageable.

## 7. Exploration Findings

The dataset exploration led to the following observations:

1. The training set contains only normal images, making it suitable for a normal-only anomaly-detection approach.
2. The test set includes three different defect categories, allowing the baseline to be evaluated across different types of anomalies.
3. Ground-truth masks provide pixel-level defect information that can support more detailed evaluation in future experiments.
4. Small defects are particularly vulnerable to information loss during resizing.
5. A 256 × 256 input resolution was selected for the initial implementation.

## 8. Next Step

Following dataset exploration, the preprocessing pipeline was implemented to resize images and masks consistently while preserving the original dataset.
