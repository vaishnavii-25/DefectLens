from pathlib import Path
from PIL import Image

train_dir = Path("data/raw/bottle/train/good")

image_paths = list(train_dir.glob("*.png"))

print("Total images:", len(image_paths))

sizes = set()
modes = set()
formats = set()

for path in image_paths:
    image = Image.open(path)

    sizes.add(image.size)
    modes.add(image.mode)
    formats.add(image.format)

print("Unique dimensions:", sizes)
print("Colour modes:", modes)
print("Image formats:", formats)