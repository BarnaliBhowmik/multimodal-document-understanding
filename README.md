
# Multimodal Document Understanding Using Vision-Language Models
<img src="docs\project_architecture.png" alt="Project Status Badge" />
A multimodal document understanding system that combines OCR-based and OCR-free Vision-Language Models with Retrieval-Augmented Generation (RAG) to extract information from documents and answer natural-language questions.

**Project Status:** Week 1 — Environment Setup and Dataset Preparation  
**Project Duration:** 6 Weeks  
**Primary Dataset:** DocVQA

---

## 1. Project Overview

Traditional document processing systems often depend heavily on OCR and may struggle with complex layouts, tables, spatial relationships and unstructured document content.

This project aims to develop a multimodal document understanding system that can process scanned documents and answer questions about their contents.

The proposed system explores two independent document understanding pipelines:

- **OCR-based pipeline:** PaddleOCR for text extraction followed by LayoutLMv3 for multimodal document understanding.
- **OCR-free pipeline:** Donut (Document Understanding Transformer), which processes document images directly using a Swin Transformer visual encoder and an autoregressive text decoder.

The outputs from both pipelines will be converted into a common text representation and integrated with a Retrieval-Augmented Generation (RAG) framework for document-based question answering.

## 2. Project Objectives

- Process scanned documents and PDF files.
- Extract textual and spatial information from documents.
- Implement and compare OCR-based and OCR-free approaches.
- Explore LayoutLMv3 and Donut for document understanding.
- Implement semantic retrieval using text embeddings and FAISS.
- Generate context-grounded answers using an LLM.
- Develop a Streamlit interface for document interaction.
- Evaluate the system using established document understanding metrics.

## 3. Proposed System Architecture

The proposed architecture consists of two parallel document understanding pipelines followed by a shared retrieval and question-answering framework.

```mermaid
flowchart TD
    A["Document Input<br/>PDF / Scanned Images"]
    B["Document Preprocessing<br/>PDF Conversion, Resizing, Normalization"]

    A --> B

    B --> C["OCR-Based Pipeline"]
    B --> D["OCR-Free Pipeline"]

    C --> E["PaddleOCR<br/>Text + Bounding Boxes"]
    E --> F["LayoutLMv3<br/>Multimodal Document Understanding"]

    D --> G["Donut"]
    G --> H["Swin Transformer<br/>Visual Encoder"]
    H --> I["Autoregressive Transformer Decoder"]

    F --> J["Common Text Representation"]
    I --> J

    J --> K["Text Chunking"]
    K --> L["Sentence Embeddings"]
    L --> M["FAISS Vector Index"]

    N["User Question"] --> O["Question Embedding"]
    O --> M

    M --> P["Relevant Context Retrieval"]
    P --> Q["LLM + RAG"]
    Q --> R["Answer with Supporting Page References"]
    R --> S["Streamlit Interface"]

    style A fill:#dbeafe,stroke:#2563eb
    style J fill:#fef3c7,stroke:#d97706
    style M fill:#dcfce7,stroke:#16a34a
    style Q fill:#f3e8ff,stroke:#9333ea
    style S fill:#dbeafe,stroke:#2563eb
```

The two document understanding pipelines operate independently. Their outputs are normalized into a common representation before entering the shared retrieval and question-answering framework.

## 4. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| OCR | PaddleOCR |
| OCR-based Model | LayoutLMv3 |
| OCR-free Model | Donut |
| Visual Encoder | Swin Transformer |
| Image Processing | OpenCV, Pillow |
| Model Framework | Hugging Face Transformers |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| Interface | Streamlit |
| Data Processing | Pandas, NumPy |
| Version Control | Git and GitHub |
| Experiment Environment | Google Colab GPU |

Local development is performed on Windows using Python 3.11. Heavy model experiments are planned for Google Colab GPU.


## 5. Datasets

### 5.1 Primary Dataset — DocVQA

The project uses the official Document Visual Question Answering (DocVQA) dataset, obtained from the [official DocVQA website](https://site.docvqa.org/datasets/docvqa).

The dataset contains scanned document images paired with natural-language questions and corresponding answer annotations.

#### Dataset Statistics

| Split | Number of Questions |
|---|---:|
| Training | 39,463 |
| Validation | 5,349 |
| Testing | 5,188 |
| **Total** | **50,000** |

#### Document Images

- Total images: 12,767
- Format: PNG
- Extracted size: Approximately 8.02 GB
- All 50,000 question records were successfully matched with their corresponding images.
- Missing image references: 0.

#### Annotation Fields

The JSON annotation files contain:

- `questionId` — Unique question identifier.
- `question` — Natural-language question.
- `image` — Corresponding document image path.
- `docId` — Document identifier.
- `ucsf_document_id` — Source document metadata.
- `ucsf_document_page_no` — Document page number.
- `answers` — Ground-truth answer annotations (training and validation).
- `question_types` — Question category information (training and validation).

The test annotations do not contain ground-truth answers.

#### Dataset Files

- `train_v1.0_withQT.json`
- `val_v1.0_withQT.json`
- `test_v1.0.json`
- `spdocvqa_images.tar.gz` — Document image archive.

#### Development Subset

A 1,200-example subset from [`nielsr/docvqa_1200_examples`](https://huggingface.co/datasets/nielsr/docvqa_1200_examples) is retained for initial development, debugging and rapid experimentation.

| Split | Number of Examples |
|---|---:|
| Training | 1,000 |
| Testing | 200 |
| **Total** | **1,200** |

This subset provides pre-extracted document words, bounding boxes and answer annotations, making it useful for initial pipeline development.

### 5.2 Supplementary Datasets

| Dataset | Intended Purpose |
|---|---|
| FUNSD | Form understanding and entity extraction |
| CORD | Receipt understanding and structured information extraction |

These supplementary datasets will be considered after the primary DocVQA pipeline is operational.


## 6. Initial Dataset Findings

Initial inspection of the downloaded DocVQA sample established the following:

- The dataset contains 1,000 training and 200 testing examples.
- Document images are stored as JPEG bytes inside Parquet files.
- The inspected sample document has a resolution of 1695 × 2025 pixels.
- The inspected example contains 56 words and 56 corresponding bounding boxes.
- Questions are available in multiple languages, including English, German, Spanish, French and Italian.
- Ground-truth answers and answer-related metadata are available.

An initial sample showed a difference between a word in the existing word annotations (`1/8/13`) and the ground-truth answer (`1/8/93`). This reinforces the need to validate extracted text and evaluate answer quality carefully.

## 7. Week-wise Implementation Roadmap

| Week | Planned Activities | Status |
|---|---|---|
| Week 1 | Environment setup, dataset inspection, image preprocessing and OCR pipeline | In Progress |
| Week 2 | LayoutLMv3 integration and initial experiments | Pending |
| Week 3 | Donut integration and comparison of OCR-based and OCR-free outputs | Pending |
| Week 4 | RAG implementation, embeddings, FAISS indexing and LLM integration | Pending |
| Week 5 | Streamlit application, end-to-end integration and evaluation | Pending |
| Week 6 | Testing, performance comparison, documentation and finalization | Pending |

### Week 1 — Environment and Dataset Preparation

**Completed:**

- Created the GitHub repository.
- Established the project directory structure.
- Configured Python 3.11.9 virtual environment.
- Installed initial development dependencies.
- Created the central project configuration file.
- Installed Hugging Face Hub and PyArrow.
- Inspected the DocVQA dataset repository and metadata.
- Downloaded the 1,200-example DocVQA sample.
- Verified the training and testing splits.
- Inspected a sample document image, question, answer, words and bounding boxes.

**Current activities:**

- Document preprocessing implementation.
- OCR integration using PaddleOCR.
- Validation of extracted text and bounding boxes.

## 8. Evaluation Metrics

| Metric | Intended Evaluation |
|---|---|
| Exact Match (EM) | Exact agreement between predicted and reference answers |
| ANLS | Similarity between predicted and reference answers, accounting for small textual differences |
| Precision | Correctly predicted entities relative to all predicted entities |
| Recall | Correctly predicted entities relative to all reference entities |
| F1-score | Harmonic mean of precision and recall |

DocVQA will primarily use Exact Match and ANLS. FUNSD and CORD will use entity extraction Precision, Recall and F1-score where applicable.

Inference time and computational resource usage may also be measured for model comparison.

## 9. Repository Structure

```text
multimodal-document-understanding/
│
├── data/
│   ├── raw/
│   │   └── docvqa/
│   ├── processed/
│   └── samples/
│
├── notebooks/
│
├── src/
│   ├── preprocessing/
│   ├── ocr/
│   ├── models/
│   ├── retrieval/
│   ├── evaluation/
│   ├── app/
│   └── config.py
│
├── tests/
├── docs/
│
├── requirements.txt
├── inspect_dataset.py
├── inspect_sample.py
└── README.md
```

## 10. Current Project Status

| Component | Status |
|---|---|
| Development environment | Completed |
| Project structure | Completed |
| DocVQA sample download | Completed |
| Dataset inspection | Completed |
| Image preprocessing | Pending |
| PaddleOCR integration | Pending |
| LayoutLMv3 integration | Pending |
| Donut integration | Pending |
| RAG and FAISS | Pending |
| LLM integration | Pending |
| Streamlit application | Pending |
| Model evaluation | Pending |

All model performance results will be added after actual experiments have been conducted and evaluated.

## 11. Future Work

- Implement and validate the OCR-based document understanding pipeline.
- Integrate a suitable pretrained LayoutLMv3 checkpoint.
- Implement the OCR-free Donut pipeline with an appropriate task-specific checkpoint.
- Develop a shared representation for outputs from both approaches.
- Integrate semantic retrieval and RAG.
- Build the interactive Streamlit application.
- Evaluate and compare both pipelines using the selected metrics.
- Document experimental findings and limitations.

---

**Note:** This repository documents the development of an academic final-year B.Tech project. Implementation status and performance claims will be updated as the work progresses.
