from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


class BottleDataset(Dataset):
    """
    PyTorch Dataset for the MVTec AD bottle category.
    """

    def __init__(
        self,
        root_dir="data/processed/bottle",
        split="train",
        image_size=(256, 256)
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size

        if split not in ("train", "test"):
            raise ValueError("split must be 'train' or 'test'")

        self.image_dir = self.root_dir / split
        self.mask_dir = self.root_dir / "ground_truth"

        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"Image directory not found: {self.image_dir}"
            )

        self.samples = []

        if split == "train":
            good_dir = self.image_dir / "good"

            for image_path in sorted(good_dir.glob("*.png")):
                self.samples.append({
                    "image_path": image_path,
                    "mask_path": None,
                    "label": 0,
                    "category": "good"
                })

        else:
            categories = sorted(
                folder.name
                for folder in self.image_dir.iterdir()
                if folder.is_dir()
            )

            for category in categories:
                category_dir = self.image_dir / category

                for image_path in sorted(category_dir.glob("*.png")):
                    mask_path = None

                    if category != "good":
                        mask_path = (
                            self.mask_dir
                            / category
                            / f"{image_path.stem}_mask.png"
                        )

                        if not mask_path.exists():
                            raise FileNotFoundError(
                                f"Missing mask: {mask_path}"
                            )

                    self.samples.append({
                        "image_path": image_path,
                        "mask_path": mask_path,
                        "label": 0 if category == "good" else 1,
                        "category": category
                    })

        if not self.samples:
            raise RuntimeError(
                f"No images found in {self.image_dir}"
            )

        print(
            f"Loaded {len(self.samples)} samples "
            f"for {self.split} dataset."
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        # Load and resize image
        image = Image.open(
            sample["image_path"]
        ).convert("RGB")

        image = image.resize(
            self.image_size,
            Image.Resampling.BILINEAR
        )

        # Convert image to tensor (C, H, W)
        image_array = np.array(
            image,
            dtype=np.float32
        ) / 255.0

        image_tensor = torch.from_numpy(
            image_array
        ).permute(2, 0, 1)

        # Load defect mask
        if sample["mask_path"] is not None:
            mask = Image.open(
                sample["mask_path"]
            ).convert("L")

            mask = mask.resize(
                self.image_size,
                Image.Resampling.NEAREST
            )

            mask_array = np.array(
                mask,
                dtype=np.uint8
            )

            mask_array = (mask_array > 0).astype(np.float32)

        else:
            mask_array = np.zeros(
                self.image_size[::-1],
                dtype=np.float32
            )

        mask_tensor = torch.from_numpy(
            mask_array
        ).unsqueeze(0)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(
                sample["label"],
                dtype=torch.long
            ),
            "category": sample["category"],
            "image_path": str(sample["image_path"])
        }


def create_dataloaders(
    root_dir="data/processed/bottle",
    batch_size=16,
    num_workers=0
):
    train_dataset = BottleDataset(
        root_dir=root_dir,
        split="train"
    )

    test_dataset = BottleDataset(
        root_dir=root_dir,
        split="test"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, test_loader
