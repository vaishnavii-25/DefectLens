# Baseline Evaluation

## 1. Objective

The baseline evaluation measures how effectively the trained CNN autoencoder distinguishes normal bottle images from defective images.

The model was trained using normal images only. During evaluation, reconstruction error is used as an anomaly score: higher reconstruction error indicates a potentially anomalous image.

## 2. Evaluation Setup

The evaluation uses the 83 images in the MVTec AD bottle test set:

- 20 normal images
- 22 broken_small images
- 20 broken_large images
- 21 contamination images

The trained checkpoint from epoch 50 is loaded for evaluation.

For each test image, the model generates a reconstruction. The image-level anomaly score is calculated using mean squared error between the original and reconstructed RGB images.

## 3. Anomaly Threshold

The anomaly threshold is calculated using the 95th percentile of reconstruction errors from the normal validation subset.

This means that a test image is classified as anomalous when its reconstruction error exceeds the threshold.

The threshold is derived from normal validation images rather than optimized using test labels.

## 4. Evaluation Metrics

The following image-level metrics are used:

- **Accuracy:** Proportion of all test images classified correctly.
- **Precision:** Proportion of predicted defective images that are actually defective.
- **Recall:** Proportion of actual defective images correctly detected.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Measures how well anomaly scores distinguish defective images from normal images across different thresholds.

## 5. Baseline Results

The initial evaluation produced the following results:

| Metric | Result |
|---|---:|
| Accuracy | 62.65% |
| Precision | 90.00% |
| Recall | 57.14% |
| F1-score | 69.23% |
| ROC-AUC | 0.7222 |

## 6. Confusion Matrix

The confusion matrix obtained from the baseline evaluation is:

| | Predicted normal | Predicted defective |
|---|---:|---:|
| Actual normal | 16 (TN) | 4 (FP) |
| Actual defective | 27 (FN) | 36 (TP) |

![Baseline confusion matrix](images/confusion_matrix.png)

The model correctly identifies 16 normal images and 36 defective images.

However, it misses 27 defective images and incorrectly classifies 4 normal images as defective.

## 7. ROC Curve

The ROC curve illustrates the relationship between the true positive rate and false positive rate at different anomaly-score thresholds.

![Baseline ROC curve](images/roc_curve.png)

The baseline ROC-AUC is **0.7222**, indicating that the model has some ability to distinguish normal and defective samples, but there is considerable room for improvement.

## 8. Reconstruction Examples

The following examples compare original images, reconstructed images, and reconstruction error maps generated during evaluation.

### Small breakage

![Small breakage reconstruction example](images/broken_small_1.png)

### Large breakage

![Large breakage reconstruction example](images/broken_large_1.png)

### Contamination

![Contamination reconstruction example](images/contamination_1.png)

### Normal image

![Normal reconstruction example](images/good_1.png)

These visualizations help examine how reconstruction errors differ between normal and defective samples.

## 9. Baseline Analysis

The baseline has relatively high precision (90%), meaning that most images classified as defective are actually defective.

However, recall is only 57.14%. The model misses 27 out of 63 defective images.

This suggests that the current threshold-based classification is conservative: it produces relatively few false positives but fails to identify many actual defects.

The ROC-AUC of 0.7222 also suggests that the model's anomaly scores have some discriminatory ability, although performance is not yet strong enough.

## 10. Limitations

The current baseline evaluation is image-level.

Although ground-truth segmentation masks are available, pixel-level anomaly detection metrics have not yet been implemented.

The baseline also uses a single threshold derived from normal validation reconstruction errors. Different threshold strategies and model configurations may affect the precision-recall trade-off.

## 11. Next Steps

The next stage will investigate targeted improvements to the baseline.

Experiments will focus on improving defect detection, particularly recall, while monitoring the effect on precision and overall anomaly discrimination.

The test set will remain reserved for final evaluation rather than being used to tune model parameters or select thresholds.
