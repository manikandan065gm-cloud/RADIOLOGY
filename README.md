# Radiology AI — Report Generation System

**Memory-Efficient AI-Based Structured Radiology Report Generation with Clinical Validation Framework**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green.svg)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-red.svg)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

A production-ready, locally deployable AI system that generates **structured radiology reports** from uploaded medical images (DICOM, PNG, JPG) using:

- 🔬 **Vision Encoder** — BLIP-2 / CLIP / ViT for image feature extraction and captioning
- 🤖 **Small Language Model** — Phi-2 or Mistral-7B (4-bit quantised) for report generation
- ⚡ **LoRA Fine-Tuning** — Parameter-efficient adaptation layer
- 🏥 **Clinical Validation** — Multi-dimensional report quality scoring
- 🌐 **Web UI** — Gradio-based professional interface
- 📄 **Export** — PDF and JSON report export
- 🐳 **Docker** — Single-command deployment

---

## System Architecture

```
Radiology Image (.dcm / .png / .jpg)
         │
         ▼
┌─────────────────────────┐
│  Preprocessing Pipeline  │  DICOM windowing, normalisation,
│  (preprocessing.py)      │  resize to 224×224
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Vision Encoder          │  BLIP-2 / CLIP
│  (model_loader.py)       │  → features + image caption
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Structured Prompt       │  Patient info + clinical context
│  Builder                 │  + image caption
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Small Language Model    │  Phi-2 / Mistral-7B-4bit
│  + LoRA Adapter          │  → free-form report text
│  (model_loader.py)       │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Report Generation       │  Section parsing & enforcement
│  Engine                  │  (5 required sections)
│  (report_generator.py)   │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Clinical Validation     │  5-dimension quality check
│  Module                  │  + weighted confidence score
│  (validation_module.py)  │
└────────────┬────────────┘
             │
             ▼
    Structured Report + Confidence Score
```

---

## Prerequisites

| Requirement | Minimum | Recommended |
|---|---|---|
| Python | 3.10 | 3.11 |
| RAM | 8 GB | 16 GB |
| GPU VRAM | — (CPU ok) | 8 GB (4-bit mode) |
| Disk Space | 10 GB | 20 GB |
| OS | Linux / macOS / Windows | Ubuntu 22.04 |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-org/radiology-ai-system.git
cd radiology-ai-system
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

For GPU support with 4-bit quantisation:
```bash
pip install bitsandbytes --extra-index-url https://download.pytorch.org/whl/cu118
```

---

## Running Locally

### Start the FastAPI backend

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at:
- `http://localhost:8000` — API root
- `http://localhost:8000/docs` — Interactive Swagger UI
- `http://localhost:8000/api/health` — Health check

### Start the Gradio frontend (new terminal)

```bash
python frontend/ui.py
```

The web interface will be available at `http://localhost:7860`

---

## Docker Deployment

### Single container

```bash
# Build
docker build -t radiology-ai:1.0.0 -f docker/Dockerfile .

# Run (CPU)
docker run -p 8000:8000 -p 7860:7860 radiology-ai:1.0.0

# Run (GPU)
docker run --gpus all -p 8000:8000 -p 7860:7860 radiology-ai:1.0.0
```

### Docker Compose (recommended)

```bash
cd docker
docker-compose up --build
```

---

## API Reference

### Generate Report

```http
POST /api/generate-report
Content-Type: multipart/form-data

image            : <file>     Required. DICOM/PNG/JPG image
patient_age      : integer    Required. Patient age in years
patient_gender   : string     Required. "Male" / "Female" / "Other"
symptoms         : string     Required. Presenting symptoms
clinical_history : string     Required. Relevant history
modality         : string     Required. "X-ray" / "CT" / "MRI"
body_region      : string     Required. "Chest" / "Brain" / "Abdomen" / …
view             : string     Optional. "PA" / "AP" / "Lateral" / …
```

**Response:**
```json
{
  "report_id": "uuid-string",
  "timestamp": "2024-01-01T12:00:00",
  "patient": { "age": 52, "gender": "Male", "symptoms": "...", ... },
  "imaging": { "modality": "X-ray", "body_region": "Chest", "view": "PA" },
  "report": {
    "examination_details": "...",
    "clinical_information": "...",
    "findings": "...",
    "impression": "...",
    "recommendations": "...",
    "confidence_score": 0.87,
    "generation_time_seconds": 45.2
  },
  "report_text": "RADIOLOGY REPORT\n...",
  "validation": {
    "is_valid": true,
    "confidence_score": 0.87,
    "section_scores": { ... },
    "issues": [],
    "warnings": ["..."],
    "suggestions": ["..."]
  }
}
```

### Export PDF

```http
GET /api/export/pdf/{report_id}
→ Returns PDF binary (application/pdf)
```

### Export JSON

```http
GET /api/export/json/{report_id}
→ Returns JSON file (application/json)
```

---

## Configuration

Set environment variables before running:

| Variable | Default | Description |
|---|---|---|
| `VISION_MODEL_ID` | `Salesforce/blip2-opt-2.7b` | HuggingFace model ID for vision encoder |
| `SLM_MODEL_ID` | `microsoft/phi-2` | HuggingFace model ID for language model |
| `LORA_ADAPTER_PATH` | `models/slm_model/lora_adapter` | Path to LoRA adapter weights |
| `USE_4BIT` | `false` | Enable 4-bit quantisation (requires CUDA) |
| `GRADIO_PORT` | `7860` | Gradio UI port |
| `BACKEND_URL` | `http://localhost:8000` | Backend URL for frontend |

---

## LoRA Fine-Tuning

To fine-tune the SLM on your own radiology report dataset:

```python
from backend.model_loader import load_slm, prepare_model_for_lora_training

model, tokenizer = load_slm()
peft_model = prepare_model_for_lora_training(model)

# Train with your dataset...
# Then save the adapter:
peft_model.save_pretrained("models/slm_model/lora_adapter")
```

---

## Project Structure

```
radiology_ai_system/
├── backend/
│   ├── __init__.py
│   ├── main.py               # FastAPI application & endpoints
│   ├── model_loader.py       # Vision encoder & SLM loading + LoRA
│   ├── report_generator.py   # Prompt engineering & report generation
│   ├── validation_module.py  # Clinical validation & confidence scoring
│   └── preprocessing.py      # DICOM/PNG/JPG preprocessing pipeline
├── frontend/
│   └── ui.py                 # Gradio web interface
├── models/
│   ├── vision_encoder/       # (populated by HuggingFace cache)
│   └── slm_model/
│       └── lora_adapter/     # Place LoRA adapter here after fine-tuning
├── data/                     # Input/output data directory
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── entrypoint.sh
├── docs/
│   └── PATENT_DOCUMENTATION.md
├── requirements.txt
└── README.md
```

---

## Clinical Validation Framework

The system evaluates each report on 5 dimensions:

| Dimension | Weight | What is Checked |
|---|---|---|
| **Completeness** | 30% | All 5 sections present and non-empty |
| **Content Length** | 15% | Per-section minimum word counts met |
| **Terminology** | 25% | Radiological terms present in findings/impression |
| **Logical Consistency** | 20% | Findings and impression are coherent |
| **Recommendation Quality** | 10% | Actionable clinical guidance present |

**Confidence Score Thresholds:**
- ≥ 0.80 → HIGH confidence (green)
- 0.60–0.79 → MODERATE confidence (amber)
- < 0.60 → LOW confidence (red) — radiologist review strongly recommended

---

## PACS Integration (Future)

The RESTful API is designed for DICOM DIMSE / DICOMweb integration:

```python
# Example: Trigger report on DICOM study receipt
import orthanc  # or pynetdicom

def on_study_received(study_id):
    dicom_bytes = orthanc.get_study_dicom(study_id)
    response = requests.post(
        "http://localhost:8000/api/generate-report",
        files={"image": dicom_bytes},
        data={...}
    )
```

---

## Disclaimer

⚠️ This system is designed to **assist** qualified radiologists and does not replace clinical judgement. All AI-generated reports must be reviewed and approved by a licensed radiologist before clinical use. The system is intended as a decision support tool only.

---

## License

MIT License — see [LICENSE](LICENSE) file.
