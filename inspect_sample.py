import pandas as pd
from pathlib import Path
from PIL import Image
from io import BytesIO

DATA_DIR = Path("data/raw/docvqa/data")
SAMPLE_DIR = Path("data/samples")
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

train_file = next(DATA_DIR.glob("train-*.parquet"))
df = pd.read_parquet(train_file)

sample = df.iloc[0]

# Extract image
image_bytes = sample["image"]["bytes"]
image = Image.open(BytesIO(image_bytes))

print("========== SAMPLE INSPECTION ==========")
print("Document ID:", sample["id"])
print("Question:", sample["query"])
print("Answers:", sample["answers"])
print("Ground truth:", sample["answer"]["text"])
print("Image format:", image.format)
print("Image dimensions:", image.size)
print("Number of words:", len(sample["words"]))
print("Number of bounding boxes:", len(sample["bounding_boxes"]))

print("\nFirst 10 words:")
print(sample["words"][:10])

# Save sample image
output_path = SAMPLE_DIR / "docvqa_sample_001.jpg"
image.convert("RGB").save(output_path)

print("\nSample image saved to:", output_path)
