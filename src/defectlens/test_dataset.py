from collections import Counter

import torch

from defectlens.dataset import create_dataloaders


def main():
    train_loader, test_loader = create_dataloaders(
        batch_size=16
    )

    print("\n========== DATASET SUMMARY ==========")

    print("Training samples:", len(train_loader.dataset))
    print("Testing samples:", len(test_loader.dataset))

    print("\n========== TRAINING CHECK ==========")

    train_batch = next(iter(train_loader))

    print("Image shape:", train_batch["image"].shape)
    print("Mask shape:", train_batch["mask"].shape)
    print("Labels:", train_batch["label"].unique())

    print("\n========== TESTING CHECK ==========")

    category_counts = Counter()
    label_counts = Counter()
    mask_pixel_counts = Counter()

    for batch in test_loader:
        for category, label, mask in zip(
            batch["category"],
            batch["label"],
            batch["mask"]
        ):
            category_counts[category] += 1
            label_counts[int(label)] += 1
            mask_pixel_counts[category] += int(
                torch.count_nonzero(mask)
            )

    print("\nCategory counts:")
    for category, count in category_counts.items():
        print(f"{category}: {count}")

    print("\nLabel counts:", dict(label_counts))

    print("\nDefect mask pixel counts:")
    for category, count in mask_pixel_counts.items():
        print(f"{category}: {count}")

    print("\nAll dataset checks completed!")


if __name__ == "__main__":
    main()
