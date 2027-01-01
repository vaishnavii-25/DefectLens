from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, random_split

from defectlens.dataset import BottleDataset
from defectlens.model import CNNAutoencoder


def get_reconstruction_scores(model, loader, device):

    scores = []
    labels = []

    with torch.no_grad():

        for batch in loader:

            images = batch["image"].to(device)

            reconstructed = model(images)

            error_maps = torch.mean(
                (images - reconstructed) ** 2,
                dim=1
            )

            image_scores = error_maps.mean(dim=(1, 2))

            scores.extend(image_scores.cpu().numpy())
            labels.extend(batch["label"].numpy())

    return np.array(scores), np.array(labels)


def calculate_metrics(y_true, y_pred, scores):

    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    accuracy = (tp + tn) / len(y_true)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    positive_scores = scores[y_true == 1]
    negative_scores = scores[y_true == 0]

    comparisons = [
        1 if p > n else 0.5 if p == n else 0
        for p in positive_scores
        for n in negative_scores
    ]

    roc_auc = np.mean(comparisons)

    sorted_indices = np.argsort(-scores)
    sorted_labels = y_true[sorted_indices]

    cumulative_tp = np.cumsum(sorted_labels == 1)

    precisions = cumulative_tp / np.arange(
        1, len(sorted_labels) + 1
    )

    total_positives = np.sum(y_true == 1)

    average_precision = np.sum(
        precisions * (sorted_labels == 1)
    ) / total_positives

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn
    }


def plot_roc_curve(y_true, scores, output_dir):

    thresholds = np.concatenate((
        [np.inf],
        np.sort(np.unique(scores))[::-1],
        [-np.inf]
    ))

    tpr_values = []
    fpr_values = []

    for threshold in thresholds:

        predictions = (scores >= threshold).astype(int)

        tp = np.sum((y_true == 1) & (predictions == 1))
        tn = np.sum((y_true == 0) & (predictions == 0))
        fp = np.sum((y_true == 0) & (predictions == 1))
        fn = np.sum((y_true == 1) & (predictions == 0))

        tpr = tp / (tp + fn)
        fpr = fp / (fp + tn)

        tpr_values.append(tpr)
        fpr_values.append(fpr)

    roc_auc = np.trapezoid(tpr_values, fpr_values)

    plt.figure(figsize=(7, 6))

    plt.plot(
        fpr_values,
        tpr_values,
        label=f"ROC Curve (AUC = {roc_auc:.4f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - DefectLens")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        output_dir / "roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    return roc_auc


def plot_confusion_matrix(metrics, output_dir):

    matrix = np.array([
        [metrics["tn"], metrics["fp"]],
        [metrics["fn"], metrics["tp"]]
    ])

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Good", "Defective"])
    ax.set_yticklabels(["Good", "Defective"])

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title("Confusion Matrix - DefectLens")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(matrix[i, j]),
                ha="center", va="center",
                fontsize=14
            )

    fig.colorbar(image, ax=ax)

    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=300
    )

    plt.show()
    plt.close()


def evaluate_model():

    batch_size = 16
    validation_ratio = 0.2
    threshold_percentile = 95

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # Load normal training dataset
    train_dataset = BottleDataset(
        root_dir="data/processed/bottle",
        split="train"
    )

    # Recreate the original training/validation split
    val_size = int(len(train_dataset) * validation_ratio)
    train_size = len(train_dataset) - val_size

    _, val_dataset = random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # Load test dataset
    test_dataset = BottleDataset(
        root_dir="data/processed/bottle",
        split="test"
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # Load trained model
    model = CNNAutoencoder().to(device)

    checkpoint_path = Path(
        "artifacts/cnn_autoencoder/best_model.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded model from epoch {checkpoint['epoch']}")

    # Calculate validation errors
    val_scores, _ = get_reconstruction_scores(
        model, val_loader, device
    )

    # Set threshold using normal validation errors
    threshold = np.percentile(
        val_scores,
        threshold_percentile
    )

    print("\nThreshold selection:")
    print(f"Percentile: {threshold_percentile}")
    print(f"Threshold: {threshold:.8f}")

    # Calculate test errors
    test_scores, test_labels = get_reconstruction_scores(
        model, test_loader, device
    )

    # Classify test images
    predictions = (test_scores > threshold).astype(int)

    # Calculate metrics
    metrics = calculate_metrics(
        test_labels,
        predictions,
        test_scores
    )

    print("\nImage-level evaluation results:")
    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Precision:         {metrics['precision']:.4f}")
    print(f"Recall:            {metrics['recall']:.4f}")
    print(f"F1-score:          {metrics['f1']:.4f}")
    print(f"ROC-AUC:           {metrics['roc_auc']:.4f}")
    print(f"Average Precision: {metrics['average_precision']:.4f}")

    print("\nConfusion Matrix:")
    print("                 Predicted")
    print("                 Good  Defective")
    print(f"Actual Good      {metrics['tn']:4d}  {metrics['fp']:4d}")
    print(f"Actual Defective {metrics['fn']:4d}  {metrics['tp']:4d}")

    # Category-wise reconstruction errors
    category_scores = {}

    for score, sample in zip(test_scores, test_dataset.samples):

        category = sample["category"]

        category_scores.setdefault(category, []).append(score)

    print("\nAverage reconstruction error by category:")

    for category, scores in category_scores.items():

        print(f"{category}: {np.mean(scores):.8f}")

    # Prepare output directory
    output_dir = Path(
        "artifacts/cnn_autoencoder/evaluation"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Plot ROC curve
    curve_auc = plot_roc_curve(
        test_labels,
        test_scores,
        output_dir
    )

    print(f"\nROC curve AUC: {curve_auc:.4f}")

    # Plot confusion matrix
    plot_confusion_matrix(
        metrics,
        output_dir
    )

    # Save reconstruction visualisations
    saved_examples = {}

    with torch.no_grad():

        for batch in test_loader:

            images = batch["image"].to(device)
            reconstructed = model(images)

            error_maps = torch.mean(
                (images - reconstructed) ** 2,
                dim=1
            )

            for i in range(len(images)):

                category = batch["category"][i]

                if saved_examples.get(category, 0) >= 2:
                    continue

                original = (
                    images[i].cpu().permute(1, 2, 0).numpy()
                )

                reconstruction = (
                    reconstructed[i].cpu().permute(1, 2, 0).numpy()
                )

                error_map = error_maps[i].cpu().numpy()

                score = error_map.mean()

                fig, axes = plt.subplots(
                    1, 3, figsize=(12, 4)
                )

                axes[0].imshow(original)
                axes[0].set_title("Original")

                axes[1].imshow(reconstruction)
                axes[1].set_title("Reconstruction")

                axes[2].imshow(error_map, cmap="hot")
                axes[2].set_title("Reconstruction Error")

                fig.suptitle(
                    f"{category} | MSE: {score:.6f}"
                )

                plt.tight_layout()

                filename = (
                    f"{category}_{saved_examples.get(category, 0) + 1}.png"
                )

                plt.savefig(output_dir / filename)
                plt.close(fig)

                saved_examples[category] = (
                    saved_examples.get(category, 0) + 1
                )

    print(f"\nAll evaluation outputs saved in: {output_dir}")


if __name__ == "__main__":
    evaluate_model()
