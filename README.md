# Document OCR Pipeline : From Pixels to Structured Data

A hands-on, notebook-driven tutorial that walks you through building an **intelligent document OCR pipeline** from scratch. Each notebook is self-contained and covers one stage of the pipeline — perfect for learning, teaching, or adapting to your own projects.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PaddleOCR](https://img.shields.io/badge/PaddleOCR-3.x-green)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## What You'll Learn

This repo teaches you how to build a **5-stage document understanding pipeline** that turns scanned documents into structured, machine-readable data:

```
📄 Document Image
    ↓
┌─────────────────────────────────────────────┐
│  Stage 1: OCR Text Extraction (PaddleOCR)   │
│  → Detect & recognize all text regions      │
├─────────────────────────────────────────────┤
│  Stage 2: Reading Order (LayoutLMv3)        │
│  → Sort text into human reading sequence    │
├─────────────────────────────────────────────┤
│  Stage 3: Layout Detection (PP-DocLayout)   │
│  → Identify tables, figures, titles, etc.   │
├─────────────────────────────────────────────┤
│  Stage 4: Region Cropping + Base64          │
│  → Extract & encode regions for VLM input   │
├─────────────────────────────────────────────┤
│  Stage 5: VLM Extraction                    │
│  → Vision-Language Model extracts data      │
└─────────────────────────────────────────────┘
    ↓
📊 Structured JSON Output
```

---

## Architecture

### End-to-End Pipeline Flow

```mermaid
flowchart TD
    A["📄 Document Image<br/>(PNG / JPG / PDF)"] --> B["<b>Stage 1</b><br/>OCR Text Extraction"]
    B --> C["<b>Stage 2</b><br/>Reading Order Prediction"]
    C --> D["<b>Stage 3</b><br/>Layout Detection"]
    D --> E["<b>Stage 4</b><br/>Region Cropping + Base64"]
    E --> F["<b>Stage 5</b><br/>VLM Structured Extraction"]
    F --> G["📊 Structured JSON Output"]

    B -.-|"PaddleOCR PP-OCRv4"| B
    C -.-|"LayoutLMv3 (layoutreader)"| C
    D -.-|"PP-DocLayout_plus-L"| D
    E -.-|"PIL / base64"| E
    F -.-|"OlmOCR / Qwen3-VL / GPT-4o"| F

    style A fill:#4A90D9,stroke:#2C5F8A,color:#fff
    style B fill:#F5A623,stroke:#C17D1A,color:#fff
    style C fill:#F5A623,stroke:#C17D1A,color:#fff
    style D fill:#F5A623,stroke:#C17D1A,color:#fff
    style E fill:#F5A623,stroke:#C17D1A,color:#fff
    style F fill:#F5A623,stroke:#C17D1A,color:#fff
    style G fill:#7ED321,stroke:#5CA018,color:#fff
```

### Service & Model Architecture

```mermaid
flowchart LR
    subgraph Input
        IMG["🖼️ Document Image"]
    end

    subgraph "Stage 1 — OCR"
        OCR_SVC["OCRService"]
        POCR["PaddleOCR<br/>PP-OCRv4"]
        OCR_SVC --> POCR
        POCR --> OCR_OUT["List&lt;OCRRegion&gt;<br/>text + bbox + confidence"]
    end

    subgraph "Stage 2 — Reading Order"
        LR_SVC["LayoutReaderService"]
        LLMv3["LayoutLMv3<br/>hantian/layoutreader"]
        HELPERS["layoutreader_helpers<br/>boxes2inputs / parse_logits"]
        LR_SVC --> HELPERS --> LLMv3
        LLMv3 --> LR_OUT["List&lt;int&gt;<br/>reading order indices"]
    end

    subgraph "Stage 3 — Layout Detection"
        LD_SVC["LayoutDetectionService"]
        PDOC["PaddleOCR<br/>PP-DocLayout_plus-L"]
        LD_SVC --> PDOC
        PDOC --> LD_OUT["List&lt;LayoutRegion&gt;<br/>type + bbox + confidence"]
    end

    subgraph "Stage 4 — Region Cropping"
        CROP["crop_region()"]
        B64["image_to_base64()"]
        CROP --> B64
        B64 --> CROP_OUT["Base64 PNG strings"]
    end

    subgraph "Stage 5 — VLM Extraction"
        VLM_SVC["VLMService"]
        OLMOCR["OlmOCR<br/>allenai/olmocr-2-7b"]
        QWEN["Qwen3-VL<br/>8B-Instruct"]
        GPT4O["GPT-4o<br/>(OpenAI API)"]
        VLM_SVC --> OLMOCR
        VLM_SVC --> QWEN
        VLM_SVC --> GPT4O
    end

    subgraph Output
        JSON["📊 Structured JSON"]
    end

    IMG --> OCR_SVC
    OCR_OUT --> LR_SVC
    OCR_OUT --> LD_SVC
    LD_OUT --> CROP
    CROP_OUT --> VLM_SVC
    VLM_SVC --> JSON

    style IMG fill:#4A90D9,stroke:#2C5F8A,color:#fff
    style JSON fill:#7ED321,stroke:#5CA018,color:#fff
```

### Data Flow Detail

```mermaid
flowchart TD
    subgraph "📄 Input"
        A[Document Image]
    end

    subgraph "Stage 1: OCR"
        B1[Text Detection<br/>DB Algorithm]
        B2[Text Recognition<br/>SVTR_LCNet]
        B1 --> B2
        B2 --> B3["OCRRegion[]<br/>• text string<br/>• 4-point polygon bbox<br/>• confidence score"]
    end

    subgraph "Stage 2: Reading Order"
        C1["Normalize bboxes<br/>to 0–1000 range"]
        C2["LayoutLMv3<br/>Token Classification"]
        C3["Parse logits →<br/>reading order indices"]
        C1 --> C2 --> C3
        C3 --> C4["Ordered text<br/>in human-reading sequence"]
    end

    subgraph "Stage 3: Layout Detection"
        D1["PP-DocLayout_plus-L<br/>Object Detection"]
        D1 --> D2["LayoutRegion[]<br/>• region_type (table, figure,<br/>&nbsp;&nbsp;chart, title, text, ...)<br/>• bbox [x1,y1,x2,y2]<br/>• confidence"]
    end

    subgraph "Stage 4: Region Cropping"
        E1["Crop each region<br/>from original image"]
        E2["Apply padding<br/>+ encode base64 PNG"]
        E1 --> E2
        E2 --> E3["Per-region base64<br/>image strings"]
    end

    subgraph "Stage 5: VLM Extraction"
        F1{"Region Type?"}
        F2["📊 Table Prompt<br/>→ extract rows/columns"]
        F3["📈 Chart Prompt<br/>→ describe data/trends"]
        F4["✍️ Signature Prompt<br/>→ detect & identify"]
        F5["📝 Generic Prompt<br/>→ extract content"]
        F1 --> F2 & F3 & F4 & F5
    end

    subgraph "📊 Output"
        G["Structured JSON<br/>per region"]
    end

    A --> B1
    A --> D1
    B3 --> C1
    D2 --> E1
    E3 --> F1
    F2 & F3 & F4 & F5 --> G

    style A fill:#4A90D9,stroke:#2C5F8A,color:#fff
    style G fill:#7ED321,stroke:#5CA018,color:#fff
    style F1 fill:#E8D44D,stroke:#B8A63D,color:#333
```

---

## Pipeline Stages & Notebooks


| # | Notebook                    | Stage                | What It Does                                         | Models Used                         |
| - | --------------------------- | -------------------- | ---------------------------------------------------- | ----------------------------------- |
| 1 | `01_ocr_extraction.ipynb`   | **OCR**              | Extracts text + bounding boxes from document images  | PaddleOCR PP-OCRv4                  |
| 2 | `02_reading_order.ipynb`    | **Reading Order**    | Predicts correct reading sequence of text blocks     | LayoutLMv3 (`hantian/layoutreader`) |
| 3 | `03_layout_detection.ipynb` | **Layout Detection** | Detects document structure (tables, figures, titles) | PP-DocLayout_plus-L                 |
| 4 | `04_region_cropping.ipynb`  | **Region Cropping**  | Crops detected regions + base64 encodes for VLM      | PIL / base64                        |
| 5 | `05_vlm_extraction.ipynb`   | **VLM Extraction**   | Sends cropped regions to Vision-Language Model       | OlmOCR / Qwen3-VL / GPT-4o          |
| 6 | `06_full_pipeline.ipynb`    | **Full Pipeline**    | Runs all 5 stages end-to-end on a single document    | All of the above                    |

> **Each notebook runs independently** — no need to execute them in order. Every notebook loads its own environment and re-runs any prerequisite stages internally.

---

## Tech Stack


| Component           | Technology                                                 | Purpose                                           |
| ------------------- | ---------------------------------------------------------- | ------------------------------------------------- |
| **OCR Engine**      | [PaddleOCR 3.x](https://github.com/PaddlePaddle/PaddleOCR) | Text detection + recognition (PP-OCRv4)           |
| **Reading Order**   | [LayoutLMv3](https://huggingface.co/hantian/layoutreader)  | Transformer-based reading order prediction        |
| **Layout Analysis** | [PP-DocLayout](https://github.com/PaddlePaddle/PaddleOCR)  | Document structure detection                      |
| **VLM**             | OlmOCR / Qwen3-VL / GPT-4o                                 | Vision-Language Models for semantic understanding |
| **Framework**       | PyTorch + PaddlePaddle                                     | Deep learning backends                            |
| **Visualization**   | Matplotlib + Pandas                                        | Interactive notebook visualizations               |

---

## Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/OCR.git
cd OCR
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

```bash
cp .env.example .env
# Edit .env and add your API keys (only needed for Stage 5)
```

### 5. Add a test image

Place a document image (PNG/JPG) in the `uploads/` folder, then update `IMAGE_PATH` in the notebook you want to run.

### 6. Run any notebook

```bash
jupyter notebook notebooks/
```

Open any notebook (e.g., `01_ocr_extraction.ipynb`) and run all cells. Each notebook is self-contained!

---

## Project Structure

```
OCR/
├── notebooks/
│   ├── 01_ocr_extraction.ipynb      # Stage 1: PaddleOCR text extraction
│   ├── 02_reading_order.ipynb       # Stage 2: LayoutLMv3 reading order
│   ├── 03_layout_detection.ipynb    # Stage 3: Document layout analysis
│   ├── 04_region_cropping.ipynb     # Stage 4: Region crop + base64
│   ├── 05_vlm_extraction.ipynb      # Stage 5: VLM structured extraction
│   └── 06_full_pipeline.ipynb       # All stages end-to-end
├── app/
│   ├── config.py                    # Environment configuration
│   └── services/
│       ├── ocr_service.py           # PaddleOCR wrapper
│       ├── layout_reader_service.py # LayoutLMv3 reading order
│       ├── layoutreader_helpers.py  # LayoutReader utility functions
│       ├── layout_detection_service.py  # Layout detection wrapper
│       └── vlm_service.py           # VLM (Vision-Language Model) client
├── uploads/                         # Place your document images here
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## How Each Stage Works

### Stage 1: OCR Text Extraction

- Uses **PaddleOCR PP-OCRv4** (state-of-the-art open-source OCR)
- Detects text regions with 4-point bounding box polygons
- Returns text content + confidence scores for each region
- Supports GPU acceleration via PaddlePaddle CUDA

### Stage 2: Reading Order Prediction

- OCR engines return text in **detection order** (random), not reading order
- **LayoutLMv3** (`hantian/layoutreader`) predicts the correct sequence
- Uses normalized bounding box coordinates as input features
- Outputs reading order indices that sort text into natural flow

### Stage 3: Layout Detection

- **PP-DocLayout_plus-L** identifies structural regions in the document
- Detects: `text`, `table`, `figure`, `chart`, `title`, `header`, `footer`, `list`
- Each region gets a type label, bounding box, and confidence score
- Enables targeted processing — tables get table extraction, charts get chart analysis

### Stage 4: Region Cropping + Base64

- Crops each detected layout region from the original high-res image
- Encodes as base64 PNG for Vision-Language Model API calls
- Applies configurable padding around region boundaries
- Prepares structured input for the VLM stage

### Stage 5: VLM Extraction

- Sends cropped region images to a **Vision-Language Model**
- Supports multiple backends: OlmOCR, Qwen3-VL, GPT-4o
- Each region type gets a specialized prompt (table → extract rows/columns, chart → describe data)
- Returns structured text/JSON from each document region

---

## GPU vs CPU


| Component        | GPU Time | CPU Time | Notes                      |
| ---------------- | -------- | -------- | -------------------------- |
| PaddleOCR        | ~2s      | ~10s     | Auto-detects CUDA          |
| LayoutLMv3       | ~1s      | ~5s      | FP16 on GPU                |
| Layout Detection | ~2s      | ~8s      | PaddlePaddle CUDA          |
| VLM              | ~3s      | N/A      | Requires GPU server or API |

The pipeline works on CPU but is significantly faster with GPU. PaddleOCR and PyTorch auto-detect available CUDA devices.

---

## Environment Variables


| Variable              | Required     | Default                    | Description                      |
| --------------------- | ------------ | -------------------------- | -------------------------------- |
| `OPENAI_API_KEY`      | Stage 5 only | —                         | OpenAI API key (if using GPT-4o) |
| `VLM_ACTIVE`          | No           | `olmocr`                   | Active VLM backend               |
| `VLM_OLMOCR_BASE_URL` | No           | `http://localhost:9001/v1` | OlmOCR vLLM endpoint             |
| `VLM_QWEN_BASE_URL`   | No           | `http://localhost:9002/v1` | Qwen3-VL vLLM endpoint           |
| `USE_GPU`             | No           | `True`                     | Enable GPU acceleration          |

---

## Troubleshooting


| Issue                               | Solution                                                                      |
| ----------------------------------- | ----------------------------------------------------------------------------- |
| `DLL load failed` on Windows        | Make sure to import`torch` **before** `paddle` (already handled in notebooks) |
| PaddleOCR crashes with PIR errors   | Environment flags are set automatically in each notebook's setup cell         |
| First run is very slow              | Models are downloaded on first run (~1 GB total). Subsequent runs use cache   |
| Stage 5 fails with connection error | Check your VLM endpoint URL or set`OPENAI_API_KEY` in `.env`                  |
| `ModuleNotFoundError`               | Run`pip install -r requirements.txt` and ensure your venv is activated        |

---

## Further Reading

- [PaddleOCR Documentation](https://paddlepaddle.github.io/PaddleOCR/)
- [LayoutLMv3 Paper](https://arxiv.org/abs/2204.08387)
- [LayoutReader Paper](https://arxiv.org/abs/2108.11591)
- [OlmOCR by Allen AI](https://github.com/allenai/olmocr)
- [Qwen-VL by Alibaba](https://github.com/QwenLM/Qwen-VL)

---

## License

MIT License — feel free to use, modify, and share.

---

**Built for learning. Star the repo if you found it useful!** ⭐
