# Data Preprocessing

## 1. Objective

The preprocessing pipeline prepares the MVTec AD bottle dataset for model training and evaluation.

The main objectives were to:
- Resize images to a consistent input resolution.
- Preserve defect regions in ground-truth masks.
- Keep the original dataset unchanged.
- Verify that the processed files have the expected dimensions and mask values.

## 2. Input and Output Directories

The original dataset is stored separately from the processed dataset.

- **Raw data:** `data/raw/`
- **Processed data:** `data/processed/bottle/`

Keeping these directories separate ensures that preprocessing does not overwrite the original images or masks.

## 3. Image Resizing

The original images have a resolution of 900 × 900 pixels.

For the initial model implementation, images were resized to:

**256 × 256 pixels**

Bilinear interpolation was used for image resizing. This provides a smooth resizing operation suitable for RGB images.

The processed images retain their three RGB channels.

## 4. Ground-Truth Mask Resizing

Ground-truth masks were resized separately from the original images.

Nearest-neighbour interpolation was used for masks rather than bilinear interpolation.

This distinction is important because masks represent discrete pixel labels. Bilinear interpolation could introduce intermediate pixel values around defect boundaries, whereas nearest-neighbour interpolation preserves the original mask labels.

Masks are subsequently treated as binary masks, with non-zero pixels representing defect regions.

## 5. Dataset Implementation

The `BottleDataset` class in `src/defectlens/dataset.py` loads the processed dataset.

### Training split

- Uses only images from `train/good`.
- Assigns the normal label `0`.
- Does not require ground-truth defect masks for training.

### Test split

- Loads normal and defective test images.
- Assigns label `0` to normal images and `1` to defective images.
- Loads ground-truth masks for defective images.
- Provides an all-zero mask for normal images.

Each sample provides:

- Image tensor: `(3, 256, 256)`
- Mask tensor: `(1, 256, 256)`
- Image-level label
- Category
- Image path

## 6. Preprocessing Verification

The preprocessing output was checked to ensure that the files were generated correctly.

The verification reported:

| Check | Result |
|---|---:|
| Processed PNG files | 355 |
| Files with incorrect dimensions | 0 |
| Expected image dimensions | 256 × 256 |
| Mask values | 0 and 255 |

The dataset loader was also tested.

It returned:

| Split | Number of samples |
|---|---:|
| Training | 209 |
| Testing | 83 |

The test set contained 63 defective samples and 20 normal samples.

## 7. Design Decisions

### Why separate raw and processed data?

Preserving the original images makes preprocessing reproducible and allows alternative preprocessing strategies to be tested later.

### Why use different interpolation methods?

Bilinear interpolation is suitable for RGB images, while nearest-neighbour interpolation preserves discrete segmentation-mask labels.

### Why use 256 × 256?

The resolution balances computational efficiency with the need to retain small defect regions, particularly in the `broken_small` category.

## 8. Outcome

The preprocessing pipeline successfully generated the processed bottle dataset.

All 355 PNG files were verified to have the expected dimensions, and the dataset loader was tested with both training and test splits.

The processed dataset is now ready for model training and evaluation.
