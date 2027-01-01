# Model Development

## 1. Model Overview

DefectLens uses a Convolutional Neural Network (CNN) Autoencoder for its initial anomaly-detection baseline.

An autoencoder learns to reconstruct its input. In this project, the model is trained using only normal bottle images. The assumption is that it learns the visual characteristics of normal bottles and may produce higher reconstruction errors for images containing defects.

## 2. Model Architecture

The model is implemented in `src/defectlens/model.py` as `CNNAutoencoder`.

It consists of two main components:

- **Encoder:** Extracts visual features and compresses the input into a lower-dimensional representation.
- **Decoder:** Reconstructs the original image from the compressed representation.

### Encoder

The encoder contains four convolutional blocks.

| Layer | Output channels | Kernel | Stride | Output dimensions |
|---|---:|---:|---:|---|
| Input | 3 | — | — | 256 × 256 |
| Conv2D + BatchNorm + ReLU | 32 | 3 × 3 | 2 | 128 × 128 |
| Conv2D + BatchNorm + ReLU | 64 | 3 × 3 | 2 | 64 × 64 |
| Conv2D + BatchNorm + ReLU | 128 | 3 × 3 | 2 | 32 × 32 |
| Conv2D + BatchNorm + ReLU | 256 | 3 × 3 | 2 | 16 × 16 |

The encoder progressively reduces spatial dimensions while increasing the number of feature channels.

Its final output has the shape:

`(batch_size, 256, 16, 16)`

### Decoder

The decoder uses four transposed convolution layers to progressively restore the spatial dimensions.

| Layer | Output channels | Kernel | Stride | Output dimensions |
|---|---:|---:|---:|---|
| ConvTranspose2D + BatchNorm + ReLU | 128 | 4 × 4 | 2 | 32 × 32 |
| ConvTranspose2D + BatchNorm + ReLU | 64 | 4 × 4 | 2 | 64 × 64 |
| ConvTranspose2D + BatchNorm + ReLU | 32 | 4 × 4 | 2 | 128 × 128 |
| ConvTranspose2D + Sigmoid | 3 | 4 × 4 | 2 | 256 × 256 |

The final Sigmoid activation constrains reconstructed pixel values to the range [0, 1].

The reconstructed image therefore has the same shape as the input:

`(batch_size, 3, 256, 256)`

## 3. Training Strategy

The model is trained using only normal images from the training split.

The 209 normal training images are divided into:

- Training subset: 168 images
- Validation subset: 41 images

A random split with seed 42 is used so that the split can be reproduced.

The validation subset is used to monitor reconstruction performance and select the best checkpoint.

## 4. Training Configuration

| Parameter | Value |
|---|---:|
| Input resolution | 256 × 256 |
| Batch size | 16 |
| Epochs | 50 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss function | Mean Squared Error (MSE) |
| Validation ratio | 20% |
| Random seed | 42 |
| Device | CPU |

### Loss Function

Mean Squared Error measures the difference between the original image and its reconstruction.

The model minimizes:

`MSE = mean((input - reconstruction)^2)`

The objective is to learn to reconstruct normal bottle images with low error.

### Optimizer

Adam is used to update the model parameters during training, with an initial learning rate of 0.001.

## 5. Training Results

The following training and validation losses were recorded during the 50-epoch baseline run.

| Epoch | Training loss | Validation loss |
|---|---:|---:|
| 1 | 0.068814 | 0.057340 |
| 2 | 0.019412 | 0.014784 |
| 3 | 0.007972 | 0.008724 |
| 20 | 0.000888 | 0.000890 |
| 25 | 0.000760 | 0.000741 |
| 40 | 0.000533 | 0.000553 |
| 50 | 0.000471 | 0.000467 |

The validation loss decreased throughout the recorded training process.

The best validation loss was **0.000467 at epoch 50**.

The best checkpoint was saved to:

`artifacts/cnn_autoencoder/best_model.pth`

The checkpoint and other generated artifacts are excluded from Git tracking through `.gitignore`.

## 6. Initial Observations

1. Training loss decreased substantially during the first few epochs.
2. Both training and validation losses continued to decrease over the recorded run.
3. The training and validation losses were close at epoch 50.
4. Low reconstruction loss on normal validation images does not by itself establish good anomaly-detection performance.

The model therefore needs to be evaluated on the separate test set containing both normal and defective images.

## 7. Implementation Files

The model development stage uses:

- `src/defectlens/model.py` — CNN autoencoder architecture.
- `src/defectlens/train.py` — training and validation procedure.
- `src/defectlens/test_model.py` — model output-shape and output-range checks.

## 8. Next Step

The trained baseline is evaluated using image-level reconstruction errors. The evaluation procedure and its results are documented in `05-baseline-evaluation.md`.
