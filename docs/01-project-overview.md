# DefectLens — Project Overview

## 1. Introduction

DefectLens is a computer vision project focused on visual anomaly detection in manufactured products. It explores the use of a convolutional autoencoder to identify defective products by learning the visual characteristics of normal samples and detecting deviations from them.

The initial implementation uses the **bottle category of the MVTec Anomaly Detection (MVTec AD) dataset**.

## 2. Problem Statement

In industrial quality inspection, defective products may contain subtle visual abnormalities such as cracks, breakages, contamination, or other surface defects.

A traditional supervised classification approach requires labelled examples of different defect types. However, collecting and labelling sufficient examples of every possible defect can be difficult.

DefectLens explores an anomaly-detection approach in which the model is trained using only normal product images. The trained model reconstructs input images, and reconstruction error is used as an indicator of whether an image may contain an anomaly.

## 3. Project Objectives

- Explore and prepare the MVTec AD bottle dataset.
- Develop a preprocessing pipeline that maintains useful visual details.
- Build a convolutional autoencoder trained on normal images.
- Use reconstruction error to identify anomalous samples.
- Evaluate the model using image-level anomaly detection metrics.
- Investigate improvements through targeted experiments.

## 4. Dataset

The project currently uses the bottle category from the MVTec AD dataset.

The dataset contains normal training images and a test set containing both normal and defective samples.

| Split / Category | Number of images |
|---|---:|
| Training — good | 209 |
| Test — good | 20 |
| Test — broken_small | 22 |
| Test — broken_large | 20 |
| Test — contamination | 21 |
| **Total test images** | **83** |

The test set contains 63 defective images and 20 normal images. Ground-truth segmentation masks are available for the defective test images.

## 5. Current Approach

The current baseline follows these steps:

1. Resize the original images to 256 × 256 pixels.
2. Train a convolutional autoencoder using normal training images only.
3. Reconstruct images using the trained model.
4. Calculate image-level reconstruction error using mean squared error (MSE).
5. Derive an anomaly threshold from the 95th percentile of reconstruction errors on the normal validation subset.
6. Classify test images based on whether their reconstruction error exceeds the threshold.
7. Evaluate the resulting predictions using image-level metrics.

## 6. Technology Stack

- Python
- PyTorch
- NumPy
- Matplotlib
- scikit-learn (where applicable to evaluation and analysis)
- Git and GitHub

## 7. Project Status

The dataset exploration and preprocessing pipeline have been implemented and tested. A CNN autoencoder baseline has been trained, and an initial image-level evaluation has been completed.

The next stage is targeted model experimentation, followed by a final evaluation and documentation of the results.

## 8. Documentation

Detailed development notes and experiment results are maintained in the following documents:

- [Dataset Exploration](02-dataset-exploration.md)
- [Data Preprocessing](03-data-preprocessing.md)
- [Model Development](04-model-development.md)
- [Baseline Evaluation](05-baseline-evaluation.md)
- [Experiments and Tuning](06-experiments-and-tuning.md)
