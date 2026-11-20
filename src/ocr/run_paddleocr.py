import json
import time
from pathlib import Path

from paddleocr import PaddleOCR

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "docvqa_full" / "images" / "ffbf0023_4.png"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "docvqa_full" / "ocr"
)


def main():
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Initializing PaddleOCR 3.x on CPU...")

    ocr = PaddleOCR(
        lang="en",
        device="cpu",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    print("\nRunning OCR...")
    start_time = time.time()

    results = ocr.predict(str(IMAGE_PATH))

    elapsed = time.time() - start_time

    if not results:
        raise RuntimeError("PaddleOCR returned no results.")

    result = results[0]
    result_data = result.json

    if not isinstance(result_data, dict):
        raise TypeError("Unexpected PaddleOCR result format.")

    output_path = OUTPUT_DIR / f"{IMAGE_PATH.stem}_ocr.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result_data, file, indent=2, ensure_ascii=False)

    result_data = result_data.get("res", result_data)

    texts = result_data.get("rec_texts", [])
    scores = result_data.get("rec_scores", [])
    boxes = result_data.get("rec_polys", result_data.get("dt_polys", []))

    print("\nOCR RESULTS")
    print("=" * 55)
    print(f"Image: {IMAGE_PATH.name}")
    print(f"Recognized text regions: {len(texts)}")
    print(f"Bounding boxes: {len(boxes)}")
    print(f"Inference time: {elapsed:.2f} seconds")

    for index, text in enumerate(texts[:20]):
        score = scores[index] if index < len(scores) else None
        print(f"{index + 1}. {text} | Confidence: {score}")

    print(f"\nJSON saved to: {output_path}")


if __name__ == "__main__":
    main()
