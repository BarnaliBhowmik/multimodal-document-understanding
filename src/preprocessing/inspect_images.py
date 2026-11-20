
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image, ImageStat

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "docvqa_full" / "images" / "documents"

def inspect_images():
    image_paths = sorted(IMAGE_DIR.glob("*.png"))

    if not image_paths:
        raise FileNotFoundError(f"No PNG images found in: {IMAGE_DIR}")

    print("=" * 60)
    print("DOCVQA IMAGE DATASET INSPECTION")
    print("=" * 60)

    print(f"Total images: {len(image_paths)}")

    dimensions = Counter()
    modes = Counter()
    file_sizes = []
    widths, heights = [], []

    sample_paths = image_paths[:100]

    for path in image_paths:
        file_sizes.append(path.stat().st_size)

    for path in sample_paths:
        try:
            with Image.open(path) as image:
                dimensions[image.size] += 1
                modes[image.mode] += 1
                widths.append(image.width)
                heights.append(image.height)
        except Exception as error:
            print(f"Could not inspect {path.name}: {error}")

    print("\nFILE INFORMATION")
    print(f"Total storage: {sum(file_sizes) / (1024**3):.2f} GB")
    print(f"Average file size: {np.mean(file_sizes) / 1024:.2f} KB")

    print("\nSAMPLE IMAGE STATISTICS (first 100 images)")
    print(f"Unique dimensions: {len(dimensions)}")
    print(f"Image modes: {dict(modes)}")
    print(f"Width range: {min(widths)} - {max(widths)} pixels")
    print(f"Height range: {min(heights)} - {max(heights)} pixels")
    print(f"Average width: {np.mean(widths):.2f}")
    print(f"Average height: {np.mean(heights):.2f}")

    print("\nMOST COMMON IMAGE DIMENSIONS")
    for size, count in dimensions.most_common(10):
        print(f"{size}: {count} images")

    print("\nSAMPLE FILES")
    for path in image_paths[:5]:
        print(path.name)

    print("\nInspection completed.")

if __name__ == "__main__":
    inspect_images()
