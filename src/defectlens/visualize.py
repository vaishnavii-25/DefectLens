from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

DATASET_DIR = Path("data/raw/bottle")

IMAGE_PATH = DATASET_DIR / "test" / "broken_large" / "000.png"
MASK_PATH = DATASET_DIR / "ground_truth" / "broken_large" / "000_mask.png"


def load_image(path):
    return np.array(Image.open(path).convert("RGB"))


def load_mask(path):
    return np.array(Image.open(path).convert("L"))


def visualize_image_and_mask(image_path, mask_path):
    image = load_image(image_path)
    mask = load_mask(mask_path)

    print("Image shape:", image.shape)
    print("Mask shape:", mask.shape)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(image)
    axes[0].set_title("Original Defective Bottle")
    axes[0].axis("off")

    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Ground-Truth Mask")
    axes[1].axis("off")

    plt.tight_layout()

    Path("artifacts").mkdir(exist_ok=True)
    plt.savefig("artifacts/bottle_visualization.png", dpi=150)
    plt.close()

    print("Visualization saved successfully!")


if __name__ == "__main__":
    visualize_image_and_mask(IMAGE_PATH, MASK_PATH)
