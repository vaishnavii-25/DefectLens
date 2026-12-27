
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import cv2
from PIL import Image


DATASET_DIR = Path("data/raw/bottle")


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


def visualize_category(category):
    image_dir = DATASET_DIR / "test" / category
    mask_dir = DATASET_DIR / "ground_truth" / category

    image_paths = sorted(image_dir.glob("*.png"))

    if not image_paths:
        print(f"No images found in {image_dir}")
        return

    columns = 4
    rows = (len(image_paths) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, 4 * rows)
    )

    axes = np.array(axes).flatten()

    for index, image_path in enumerate(image_paths):
        mask_path = mask_dir / f"{image_path.stem}_mask.png"

        image = load_image(image_path)
        mask = load_mask(mask_path)

        axes[index].imshow(image)

        masked_region = np.ma.masked_where(mask == 0, mask)

        axes[index].imshow(
            masked_region,
            cmap="Reds",
            alpha=0.5
        )

        axes[index].set_title(image_path.name)
        axes[index].axis("off")

    for index in range(len(image_paths), len(axes)):
        axes[index].axis("off")

    plt.tight_layout()

    Path("artifacts").mkdir(exist_ok=True)

    output_path = Path("artifacts") / f"{category}_contact_sheet.png"

    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Contact sheet saved: {output_path}")


def inspect_all_categories():
    categories = ["broken_small", "broken_large", "contamination"]
    all_results = []

    for category in categories:
        mask_dir = DATASET_DIR / "ground_truth" / category
        mask_paths = sorted(mask_dir.glob("*_mask.png"))

        print(f"\n{'=' * 45}")
        print(f"CATEGORY: {category}")
        print(f"Masks found: {len(mask_paths)}")
        print("=" * 45)

        for mask_path in mask_paths:
            mask = load_mask(mask_path)
            binary = (mask > 0).astype(np.uint8)

            count, _, stats, _ = cv2.connectedComponentsWithStats(
                binary,
                connectivity=8
            )

            areas = []

            for i in range(1, count):
                x, y, width, height, area = stats[i]
                areas.append(int(area))

            defect_pixels = int(np.count_nonzero(binary))
            coverage = defect_pixels / binary.size * 100

            result = {
                "category": category,
                "image": mask_path.name,
                "regions": len(areas),
                "defect_pixels": defect_pixels,
                "coverage_percent": round(coverage, 4),
                "smallest_region": min(areas, default=0),
                "largest_region": max(areas, default=0)
            }

            all_results.append(result)

            print(
                f"{mask_path.name}: "
                f"regions={len(areas)}, "
                f"coverage={coverage:.4f}%, "
                f"smallest={min(areas, default=0)} px, "
                f"largest={max(areas, default=0)} px"
            )

    if not all_results:
        print("No ground-truth masks found.")
        return

    Path("artifacts").mkdir(exist_ok=True)

    csv_path = Path("artifacts/all_mask_analysis.csv")

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(all_results)

    print("\nAll categories inspected!")
    print(f"Results saved to: {csv_path}")


if __name__ == "__main__":
    inspect_all_categories()
