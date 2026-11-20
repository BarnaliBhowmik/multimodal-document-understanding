import json
import random
import time
from pathlib import Path

from paddleocr import PaddleOCR

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "docvqa_full" / "images"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "docvqa_full" / "ocr"
)

EXISTING_TEST = "ffbf0023_4.png"


def main():
    images = sorted(IMAGE_DIR.glob("*.png"))
    candidates = [p for p in images if p.name != EXISTING_TEST]

    if len(candidates) < 2:
        raise RuntimeError("Not enough images for OCR testing.")

    random.seed(42)
    selected = random.sample(candidates, 2)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Selected test images:")
    for path in selected:
        print("-", path.name)

    ocr = PaddleOCR(
        lang="en",
        device="cpu",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    for image_path in selected:
        print(f"\nProcessing: {image_path.name}")
        start = time.time()

        results = ocr.predict(str(image_path))
        elapsed = time.time() - start

        if not results:
            print("WARNING: No OCR results returned.")
            continue

        data = results[0].json
        output_path = OUTPUT_DIR / f"{image_path.stem}_ocr.json"

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        result = data.get("res", data)
        texts = result.get("rec_texts", [])
        scores = result.get("rec_scores", [])
        boxes = result.get("rec_polys", result.get("dt_polys", []))

        print("Text regions:", len(texts))
        print("Bounding boxes:", len(boxes))
        print(
            "Average confidence:",
            f"{sum(scores) / len(scores):.4f}" if scores else "N/A"
        )
        print(f"Inference time: {elapsed:.2f} seconds")

        print("Sample recognized text:")
        for text in texts[:5]:
            print("-", text)

        print("Saved:", output_path)


if __name__ == "__main__":
    main()
