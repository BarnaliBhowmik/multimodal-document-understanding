
from pathlib import Path
from PIL import Image, ImageOps, ImageFilter
from tqdm import tqdm
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT / "data" / "raw" / "docvqa_full"
    / "images" / "documents"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "docvqa_full" / "images"
)

MAX_DIMENSION = 1024


def preprocess_image(image_path, output_path, max_dimension=MAX_DIMENSION,
                     denoise=False):
    """Validate, resize and normalize a document image."""

    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image)

        # Convert to grayscale only when necessary.
        if image.mode != "L":
            image = image.convert("L")

        # Preserve aspect ratio while limiting the longest dimension.
        image.thumbnail(
            (max_dimension, max_dimension),
            Image.Resampling.LANCZOS
        )

        # Optional noise reduction; disabled by default.
        if denoise:
            image = image.filter(ImageFilter.MedianFilter(size=3))

        # Normalize pixel values to the full grayscale range.
        image = ImageOps.autocontrast(image)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path, format="PNG", optimize=True)

        return image.size


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess DocVQA document images."
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only the first N images for testing."
    )
    parser.add_argument(
        "--max-dimension", type=int, default=MAX_DIMENSION
    )
    parser.add_argument(
        "--denoise", action="store_true",
        help="Apply optional median-filter noise reduction."
    )
    args = parser.parse_args()

    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory not found: {INPUT_DIR}")

    image_paths = sorted(INPUT_DIR.glob("*.png"))

    if args.limit is not None:
        image_paths = image_paths[:args.limit]

    if not image_paths:
        raise RuntimeError("No PNG images found.")

    print("=" * 55)
    print("DOCVQA IMAGE PREPROCESSING")
    print("=" * 55)
    print(f"Images to process: {len(image_paths)}")
    print(f"Maximum dimension: {args.max_dimension}")
    print(f"Denoising enabled: {args.denoise}")
    print(f"Output directory: {OUTPUT_DIR}")

    successful = 0
    failed = []

    for image_path in tqdm(image_paths, desc="Processing"):
        output_path = OUTPUT_DIR / image_path.name

        try:
            preprocess_image(
                image_path,
                output_path,
                max_dimension=args.max_dimension,
                denoise=args.denoise
            )
            successful += 1

        except Exception as error:
            failed.append((image_path.name, str(error)))

    print("\nPREPROCESSING SUMMARY")
    print(f"Successfully processed: {successful}")
    print(f"Failed: {len(failed)}")

    if failed:
        print("\nFailed files:")
        for filename, error in failed[:10]:
            print(f"{filename}: {error}")


if __name__ == "__main__":
    main()
