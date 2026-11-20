# Week 1 Progress Report — Environment Setup, Dataset Preparation and OCR Integration

## 1. Week 1 Objectives

The primary objectives were to establish the development environment, acquire and inspect the DocVQA dataset, implement document image preprocessing, and integrate an OCR engine for extracting text and spatial information from document images.

## 2. Development Environment

| Component | Configuration |
|---|---|
| Operating System | Windows |
| Python | 3.11.9 |
| Image Processing | OpenCV 4.10.0, Pillow |
| OCR Framework | PaddleOCR 3.7.0 |
| OCR Backend | PaddlePaddle 3.2.0 |
| OCR Device | CPU |
| Development Environment | VS Code, Python virtual environment |
| Version Control | Git and GitHub |

### Implementation Decisions

Python 3.11.9 was selected for compatibility with the planned machine learning and document-processing libraries. A virtual environment was created to isolate project dependencies and reduce version conflicts.

The development machine does not have an NVIDIA GPU. Therefore, PaddleOCR was configured for CPU inference. GPU-intensive model experiments, including LayoutLMv3 and Donut, are planned for Google Colab.

## 3. Dataset Acquisition and Inspection

### 3.1 Primary Dataset: DocVQA

The official DocVQA dataset was downloaded from the [DocVQA website](https://site.docvqa.org/datasets/docvqa).

| Dataset Split | Number of Questions |
|---|---:|
| Training | 39,463 |
| Validation | 5,349 |
| Test | 5,188 |
| **Total** | **50,000** |

Additional dataset observations:

- Total document images: 12,767 PNG images.
- Extracted image storage: approximately 8.02 GB.
- Training and validation annotations contain reference answers.
- Test annotations do not contain answer labels.
- All 50,000 annotation image references were successfully matched with the extracted images.
- Missing image references: 0.

The annotations contain fields such as question ID, question text, image path, document ID, page number and data split. Training and validation records also contain reference answers and question-type information.

### 3.2 Development Subset

A separate Hugging Face subset, [`nielsr/docvqa_1200_examples`](https://huggingface.co/datasets/nielsr/docvqa_1200_examples), was inspected.

| Split | Examples |
|---|---:|
| Training | 1,000 |
| Testing | 200 |
| Total | 1,200 |

This subset is intended for rapid development and debugging. The official DocVQA dataset remains the primary dataset for project evaluation.

### Dataset Selection Justification

The official DocVQA dataset was selected because it provides document images paired with natural-language questions and answers, directly matching the project's document question-answering objective.

The smaller subset is retained for faster experimentation without repeatedly processing the complete dataset.

## 4. Document Image Inspection and Preprocessing

### 4.1 Initial Inspection

A preliminary inspection of 100 document images revealed:

- All 100 inspected images were grayscale.
- Image dimensions varied considerably.
- Width ranged from 830 to 2,311 pixels.
- Height ranged from 414 to 2,308 pixels.
- Average dimensions were approximately 1,747 × 2,049 pixels.

### 4.2 Preprocessing Implementation

A preprocessing script was implemented at:

`src/preprocessing/preprocess_images.py`

The pipeline performs:

1. Image loading and EXIF orientation correction.
2. Conversion to grayscale where necessary.
3. Resizing while preserving the original aspect ratio.
4. Limiting the maximum image dimension to 1,024 pixels.
5. Optional median-filter denoising.
6. Contrast enhancement using autocontrast.
7. Saving the processed images in PNG format.

The optional denoising operation is disabled by default to avoid unnecessary loss of fine text details.

### 4.3 Preprocessing Results

| Parameter | Result |
|---|---:|
| Total input images | 12,767 |
| Successfully processed | 12,767 |
| Failed images | 0 |
| Maximum output dimension | 1,024 pixels |
| Output format | PNG |
| Output mode | Grayscale |
| Aspect ratio | Preserved |
| Processing time | Approximately 52 minutes 23 seconds |
| Average throughput | Approximately 4.06 images/second |

All processed images were validated for dimensions, image mode and format. Aspect-ratio preservation was also checked.

### Preprocessing Decisions and Justification

- **Aspect-ratio preservation:** Document images have different dimensions. Forced square resizing could distort text and document layout.
- **Maximum dimension of 1,024 pixels:** Provides a practical compromise between retaining document readability and reducing image size for subsequent processing.
- **Grayscale conversion:** Avoids unnecessary colour information for predominantly scanned text documents.
- **PNG output:** Avoids introducing additional lossy compression artefacts.
- **Optional denoising:** Kept disabled by default to preserve fine text details.
- **Separate raw and processed directories:** Preserves the original dataset and supports reproducibility.

## 5. OCR Integration

### 5.1 OCR Engine Selection

PaddleOCR 3.7.0 was selected for initial OCR integration, using PaddlePaddle 3.2.0 as its backend.

The OCR pipeline uses:

- PP-OCRv6 Medium text detection model.
- PP-OCRv6 Medium text recognition model.
- English language configuration.
- CPU inference.

The implementation uses the PaddleOCR 3.x `predict()` API.

### OCR Selection Justification

PaddleOCR provides both text recognition and corresponding spatial information. This is important because the proposed LayoutLMv3 pipeline requires textual content and bounding-box coordinates.

OCR was integrated before LayoutLMv3 so that its output could be independently tested and reused in later stages.

### 5.2 OCR Pipeline

Implementation files:

- `src/ocr/run_paddleocr.py`
- `src/ocr/test_paddleocr_batch.py`

The pipeline:

1. Loads a processed document image.
2. Detects text regions.
3. Recognizes text within the detected regions.
4. Extracts confidence scores.
5. Extracts bounding-box coordinates.
6. Saves the results as structured JSON files.

### 5.3 Initial OCR Testing Results

OCR was tested on three document images.

| Image | Text Regions | Bounding Boxes | Average Confidence | Inference Time |
|---|---:|---:|---:|---:|
| ffbf0023_4.png | 100 | 100 | 93.89% | 137.54 s |
| txpn0095_15.png | 48 | 48 | 95.85% | 58.60 s |
| gybn0226_11.png | 76 | 76 | 96.34% | 60.29 s |
| **Total** | **224** | **224** | — | **256.43 s** |

The three OCR executions completed successfully. Each detected text region had a corresponding bounding box, and the structured results were saved in JSON format.

The weighted average OCR confidence across the three samples was approximately **94.6%**, calculated using the number of detected text regions in each image.

**Important:** These values represent OCR model confidence scores, not measured OCR accuracy. Ground-truth text comparison and character/word error rate evaluation have not yet been performed.

### 5.4 Initial Findings

- PaddleOCR successfully detected and recognized text in all three test images.
- Bounding-box coordinates were returned alongside recognized text.
- OCR output was successfully serialized into JSON.
- Recognition confidence was relatively high across the three samples.
- CPU inference was relatively slow, particularly for the first image.

The observed inference times are preliminary and may vary depending on model initialization, caching, image complexity and system load.

## 6. Data Organization and Version Control

The project repository was organized into separate directories for:

- Raw datasets and annotations.
- Processed images and OCR outputs.
- Sample images.
- Preprocessing scripts.
- OCR scripts.
- Model integration.
- Retrieval and evaluation.
- Application development.
- Tests and documentation.

The raw dataset, processed images and generated OCR outputs are excluded from Git tracking through `.gitignore`.

### Version Control Decision

Large datasets and generated intermediate files should not be committed to GitHub. Separating source code from data makes the repository easier to maintain, reduces repository size and allows the processing pipeline to be reproduced independently.

## 7. Week 1 Completion Summary

| Task | Status |
|---|---|
| Python environment setup | Completed |
| Project directory structure | Completed |
| Dependency installation and verification | Completed |
| Official DocVQA dataset download | Completed |
| Annotation inspection | Completed |
| Annotation-to-image matching | Completed |
| Image inspection | Completed |
| Preprocessing implementation | Completed |
| Full dataset preprocessing | Completed |
| Processed image validation | Completed |
| PaddleOCR installation | Completed |
| OCR integration | Completed |
| Initial OCR testing on three images | Completed |
| Structured OCR JSON generation | Completed |

## 8. Limitations and Pending Work

The following activities have not yet been completed:

- Full-dataset OCR processing.
- Ground-truth OCR accuracy evaluation.
- LayoutLMv3 integration and fine-tuning.
- Donut integration.
- Comparative evaluation of OCR-based and OCR-free approaches.
- RAG implementation and FAISS indexing.
- LLM integration and answer generation.
- Streamlit application development.

Full-dataset OCR processing is deferred until a robust batch-processing pipeline with checkpointing and error handling is implemented.

## 9. Week 1 Outcome

Week 1 established the development environment and prepared the official DocVQA dataset for subsequent experiments. All 12,767 document images were successfully preprocessed and validated. PaddleOCR was integrated and tested on three sample images, successfully producing recognized text, confidence scores and bounding-box coordinates.

The project is now ready to proceed to LayoutLMv3 integration in Week 2.

These results establish implementation progress and preliminary system functionality. They do not yet establish end-to-end document question-answering performance.