from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLES_DIR = DATA_DIR / "samples"

# Project settings
PROJECT_NAME = "Multimodal Document Understanding"
PRIMARY_DATASET = "DocVQA"

# Image preprocessing
IMAGE_SIZE = (1024, 1024)

# Retrieval settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 5
