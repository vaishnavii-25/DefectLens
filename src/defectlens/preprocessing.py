
from pathlib import Path
from PIL import Image


RAW_DIR = Path("data/raw/bottle")
PROCESSED_DIR = Path("data/processed/bottle")

IMAGE_SIZE = (256, 256)

IMAGE_CATEGORIES = {
    "train": ["good"],
    "test": [
        "good",
        "broken_small",
        "broken_large",
        "contamination"
    ]
}

MASK_CATEGORIES = [
    "broken_small",
    "broken_large",
    "contamination"
]


def resize_images():
    for split, categories in IMAGE_CATEGORIES.items():
        for category in categories:
            source_dir = RAW_DIR / split / category
            destination_dir = PROCESSED_DIR / split / category

            destination_dir.mkdir(parents=True, exist_ok=True)

            image_paths = sorted(source_dir.glob("*.png"))

            for image_path in image_paths:
                with Image.open(image_path) as image:
                    resized = image.resize(
                        IMAGE_SIZE,
                        Image.Resampling.BILINEAR
                    )

                    resized.save(destination_dir / image_path.name)

            print(f"{split}/{category}: {len(image_paths)} images processed")


def resize_masks():
    for category in MASK_CATEGORIES:
        source_dir = RAW_DIR / "ground_truth" / category
        destination_dir = PROCESSED_DIR / "ground_truth" / category

        destination_dir.mkdir(parents=True, exist_ok=True)

        mask_paths = sorted(source_dir.glob("*_mask.png"))

        for mask_path in mask_paths:
            with Image.open(mask_path) as mask:
                resized = mask.resize(
                    IMAGE_SIZE,
                    Image.Resampling.NEAREST
                )

                resized.save(destination_dir / mask_path.name)

        print(f"ground_truth/{category}: {len(mask_paths)} masks processed")


def verify_processed_data():
    image_paths = sorted(PROCESSED_DIR.rglob("*.png"))

    incorrect_dimensions = []
    mask_values = set()

    for path in image_paths:
        with Image.open(path) as image:
            if image.size != IMAGE_SIZE:
                incorrect_dimensions.append(str(path))

            if "ground_truth" in path.parts:
                mask_values.update(image.getdata())

    print("\n========== VERIFICATION ==========")
    print("Total processed PNG files:", len(image_paths))
    print("Incorrect dimensions:", len(incorrect_dimensions))

    if incorrect_dimensions:
        print("Files with incorrect dimensions:")
        for path in incorrect_dimensions:
            print(path)

    print("Ground-truth mask pixel values:", sorted(mask_values))
    print("All dimensions correct:", len(incorrect_dimensions) == 0)


def main():
    print("Starting image preprocessing...\n")

    resize_images()
    resize_masks()

    verify_processed_data()

    print("\nPreprocessing completed!")
    print("Output directory:", PROCESSED_DIR)


if __name__ == "__main__":
    main()
