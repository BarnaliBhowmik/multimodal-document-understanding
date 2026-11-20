import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw/docvqa/data")

train_file = next(DATA_DIR.glob("train-*.parquet"))
test_file = next(DATA_DIR.glob("test-*.parquet"))

train_df = pd.read_parquet(train_file)
test_df = pd.read_parquet(test_file)

print("========== DATASET OVERVIEW ==========")
print("Training samples:", len(train_df))
print("Testing samples:", len(test_df))

print("\n========== COLUMN NAMES ==========")
print(train_df.columns.tolist())

print("\n========== DATA TYPES ==========")
print(train_df.dtypes)

print("\n========== FIRST TRAINING SAMPLE ==========")
for column in train_df.columns:
    value = train_df.iloc[0][column]
    if isinstance(value, dict):
        print(f"{column}: Dictionary keys = {list(value.keys())}")
    else:
        print(f"{column}: {str(value)[:300]}")

print("\n========== FIRST TEST SAMPLE ==========")
print(test_df.iloc[0].to_dict())
