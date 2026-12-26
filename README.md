# TBSentinel

<p align="center">
  <strong>A privacy-aware, federated clinical decision-support platform for chest X-ray screening and explainable AI</strong>
</p>

<p align="center">
  <a href="https://react.dev/"><img src="https://img.shields.io/badge/Frontend-React_19_+_TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React 19 + TypeScript"></a>
  <a href="https://tailwindcss.com/"><img src="https://img.shields.io/badge/Styles-Tailwind_CSS_v4_+_shadcn/ui-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white" alt="Tailwind CSS"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/Deep_Learning-PyTorch_2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.x"></a>
  <a href="https://flower.ai/"><img src="https://img.shields.io/badge/Federated_Learning-Flower-00D2FF?style=for-the-badge" alt="Flower federated learning"></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Interface-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"></a>
  <a href="https://www.postgresql.org/"><img src="https://img.shields.io/badge/Database-PostgreSQL_16-336791?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL 16"></a>
  <a href="https://min.io/"><img src="https://img.shields.io/badge/Object_Storage-MinIO-C72C48?style=for-the-badge&logo=minio&logoColor=white" alt="MinIO"></a>
  <a href="https://www.docker.com/"><img src="https://img.shields.io/badge/Containers-Docker_Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker Compose"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge" alt="MIT License"></a>
</p>

> [!CAUTION]
> **RESEARCH PROTOTYPE — NOT FOR PRIMARY CLINICAL DIAGNOSIS**
---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Core Technology Stack](#core-technology-stack)
- [Key Clinical Features](#key-clinical-features)
- [Reported Model Benchmarks](#reported-model-benchmarks)
- [Dataset and Reported Results](#dataset-and-reported-results)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Option 1: Full-Stack Docker Compose (Recommended)](#option-1-full-stack-docker-compose-recommended)
  - [Option 2: Hybrid Local Development (Vite HMR + Containerized Backend)](#option-2-hybrid-local-development-vite-hmr--containerized-backend)
  - [Option 3: Pure Local Python Environment](#option-3-pure-local-python-environment)
- [Access Points & Default Credentials](#access-points--default-credentials)
- [Testing & Quality Assurance](#testing--quality-assurance)
- [Privacy, Security, and Compliance](#privacy-security-and-compliance)
- [Citation](#citation)
- [License](#license)

> **Research prototype — not for clinical diagnosis.** TBSentinel is intended for academic, educational, and research evaluation. It has not been established as a clinically validated medical device and must not be used as a substitute for professional medical advice, radiologist interpretation, or standard diagnostic workflows.

## Overview

Tuberculosis (TB) and pneumonia represent major global pulmonary health burdens where timely radiological triage can substantially reduce morbidity and transmission. **TBSentinel** is a research-oriented, full-stack, multimodal medical imaging platform built to explore clinical computer-aided diagnosis:

1. **Multiclass Pulmonary Screening**: Fast triaging of standard chest radiographs (CXR) into **Normal**, **Tuberculosis (TB)**, and **Pneumonia**.
2. **Explainable AI (XAI)**: PyTorch Grad-CAM saliency heatmaps that visually localize anatomical regions of interest (e.g., apical infiltrates, cavitary lesions, consolidations) that influenced the network's prediction.
3. **Privacy-Preserving Federated Learning**: Distributed training via Flower (FedAvg and FedProx), allowing decentralized hospital nodes to collaboratively optimize neural networks without transmitting sensitive patient radiographs off-premise.
4. **Modern Clinical Application Architecture**: Production-grade React 19 and Streamlit interfaces backed by asynchronous FastAPI services, PostgreSQL relational storage, and MinIO object storage.

The repository also includes binary TB-classification experiments, Grad-CAM visualizations, and SHAP-based feature-importance tooling where supported by the configured model and input pipeline. These capabilities support experimentation and model inspection, not clinical diagnosis.

## Key Features

- **Chest X-ray classification:** Three-class screening for Normal, TB, and Pneumonia, alongside binary TB experiments.
- **Federated learning:** Flower-based training workflows using FedAvg and FedProx strategies.
- **Explainability tools:** Grad-CAM heatmaps and supported SHAP-based feature-importance analysis.
- **API service:** FastAPI endpoints for inference and explanation workflows.
- **Interactive interfaces:** React clinical UI and a Streamlit research dashboard.
- **Containerized deployment:** Docker Compose configuration for running services together.
- **Automated checks:** Pytest suite and an inference verification script.

---

## System Architecture

The diagram below illustrates the intended high-level workflow. In a federated setup, each institution retains its local dataset and participates by exchanging model updates with the aggregation server.

```mermaid
flowchart TD
    subgraph Institutions["Local Institutions / Training Nodes"]
        C1["Hospital Node 1<br/>Local Dataset"]
        C2["Hospital Node 2<br/>Local Dataset"]
        C3["Hospital Node 3<br/>Local Dataset"]
    end

    subgraph FL["Federated Aggregation"]
        Server["Flower Server<br/>FedAvg / FedProx"]
        GlobalModel["Global EfficientNet-B3 Model"]
    end

    subgraph Host["Host Access Points (localhost)"]
        P3000["Port 3000<br/>React Clinical App"]
        P8000["Port 8000<br/>FastAPI Docs & API"]
        P8501["Port 8501<br/>Streamlit Research UI"]
        P9001["Port 9001<br/>MinIO Console"]
    end

    subgraph Docker["Docker Network"]
        Frontend["React + Nginx<br/>Clinical SPA"]
        API["FastAPI + PyTorch Engine"]
        DB[(PostgreSQL 16)]
        S3[(MinIO Object Storage)]
        Streamlit["Streamlit Dashboard"]
    end

    C1 -->|"Model updates"| Server
    C2 -->|"Model updates"| Server
    C3 -->|"Model updates"| Server
    Server --> GlobalModel
    GlobalModel --> API

    User["Clinician / Researcher / Admin"] --> P3000 --> Frontend
    User --> P8000 --> API
    User --> P8501 --> Streamlit
    User --> P9001 --> S3

    Frontend -->|"/api/* and /health proxy"| API
    Streamlit -->|"Inference requests"| API
    API -->|"Assessment records"| DB
    API -->|"CXR and heatmap storage"| S3
    API -->|"Prediction and explanations"| Streamlit
```

**Privacy note:** Federated learning reduces the need to transfer raw training data, but model updates can still reveal information in some circumstances. Federated learning alone is not a formal privacy guarantee; assess secure aggregation, differential privacy, access controls, and transport security before any real-world deployment.

## Core Technology Stack

| Layer | Technologies | Purpose |
|---|---|---|
| **Frontend** | React 19, TypeScript, Vite, Tailwind CSS v4, shadcn/ui, Recharts, Lucide Icons, TanStack Query | Responsive clinical dashboard, image upload drag-and-drop, interactive Grad-CAM heatmap viewer, history registry, and RBAC admin panel. |
| **API & Business Logic** | FastAPI, Python 3.10+, Pydantic v2, Python-Jose (JWT), Passlib / Argon2, Alembic | Asynchronous REST API, token management, schema migrations, and clinical business logic. |
| **Deep Learning & XAI** | PyTorch 2.x, Torchvision, Albumentations, OpenCV, PyTorch-GradCAM | EfficientNet-B3 multi-class and binary pulmonary classifiers, automated focus zone detection, and saliency heatmaps. |
| **Relational Database** | PostgreSQL 16 (via `asyncpg` + SQLModel) | Persistent storage for users, authentication credentials, clinical assessments, probability vectors, and clinician notes. |
| **Object Storage** | MinIO (S3-compatible) | Storage for ingested CXR radiographs and generated Grad-CAM heatmaps with presigned browser URLs. |
| **Federated Learning** | Flower (`flwr`), NumPy, Hydra | Multi-node federated training simulations with FedAvg and FedProx strategies. |
| **Containerization** | Docker, Docker Compose, Nginx Alpine | One-command multi-service orchestration with persistent volumes and automated entrypoint migrations. |

---

## Key Clinical Features

### 1. Clinical Dashboard
- **Institutional Metrics**: Real-time KPI cards tracking total assessments and class distributions.
- **Visual Analytics**: Interactive Recharts breakdown of diagnostic distributions.
- **Recent Assessments Table**: Quick access to recent screening cases.
- **System Telemetry**: Live connectivity indicators for API, model, and storage availability.

### 2. New Assessment & Grad-CAM Workflow
- **Validated Image Ingestion**: Drag-and-drop CXR upload with format and size validation.
- **Multi-Class Prediction**: Real-time probabilities across Normal, Tuberculosis, and Pneumonia.
- **Interactive Explainability**: Grad-CAM heatmaps with opacity, side-by-side, and overlay controls.
- **Clinician Notes**: Structured findings stored with assessments in PostgreSQL.

### 3. Patient History Registry
- Searchable assessment history by patient ID, prediction, confidence, and date.
- Detailed probability and image inspection with editable clinician notes.
- Role-based history scoping for clinicians, researchers, and administrators.

### 4. Admin User Management (RBAC)
- Strict multi-tenant permissions (`admin`, `clinician`, `researcher`).
- Idempotent startup provisioning, account editing, suspension, and password reset.

### 5. Companion Research Dashboard (Streamlit)
- Preserved for researchers and evaluators to inspect binary benchmarks and offline experiment logs.

---

## Reported Model Benchmarks

TBSentinel models were evaluated on a benchmark of **12,029 chest radiographs** assembled from TBX11K and RSNA Pneumonia / Normal datasets:

| Checkpoint | Diagnostic Task | Accuracy | Macro F1-Score | Macro ROC-AUC |
|---|---|---|---|---|
| `multiclass_efficientnet_b3_best.pt` *(Default)* | **3-Class**: Normal / TB / Pneumonia | **95.51%** | **0.9671** | **0.9909** |
| `tb_efficientnet_b3_best.pt` | Centralized Binary: TB vs. Non-TB | 96.20% | 0.9580 | 0.9890 |
| `tb_federated_fedavg_best.pt` | Federated Binary: Flower FedAvg | 94.80% | 0.9410 | 0.9780 |
| `tb_federated_fedprox_best.pt` | Federated Binary: Flower FedProx | 95.10% | 0.9460 | 0.9810 |

> [!NOTE]
> These are project-reported figures, not independently verified clinical performance claims. Metrics depend on test-set construction, class balance, patient-level separation, preprocessing, threshold selection, scanner hardware, patient demographics, and comorbidity prevalence.

Before using these metrics in a report or publication, document dataset versions, split strategy, per-class metrics, confusion matrix, confidence intervals, and exact reproduction commands. Check the original dataset terms before downloading, redistributing, or using data.

---

## Repository Structure

```text
TBSentinel/
├── artifacts/checkpoints/       # Trained model weights and evaluation artifacts
├── alembic/                     # Database schema migrations
├── configs/                     # Hydra model, data, inference, and federation configuration
├── docker/                      # API, dashboard, frontend, and migration container support
├── docs/                        # Technical documentation and dataset cards
├── frontend/                    # Streamlit research interface
├── frontend-react/              # React + Vite clinical application
├── notebooks/                   # Exploratory analysis and experiments
├── scripts/                     # Training, preprocessing, and verification utilities
├── src/
│   ├── auth/                    # JWT, password hashing, and RBAC
│   ├── db/                      # SQLModel entities and database sessions
│   ├── federation/              # Flower clients and aggregation strategies
│   ├── inference/               # FastAPI endpoints and inference logic
│   ├── models/                  # EfficientNet-B3 model definitions
│   ├── training/                # Centralized and federated training workflows
│   ├── storage.py               # MinIO object storage
│   └── server.py                # FastAPI application entry point
├── tests/                       # Unit and integration tests
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- **Docker Desktop** (Engine 24.0+ and Compose v2) **OR**
- **Python 3.10+** and **Node.js 20+** for manual development
- Git
- A compatible NVIDIA GPU and CUDA setup is optional for GPU-accelerated training

You may need to obtain model checkpoints or datasets separately if they are not included in the repository.

### Option 1: Full-Stack Docker Compose (Recommended)

```bash
# 1. Clone the repository
git clone https://github.com/Shashankrawat1504/TBSentinel.git
cd TBSentinel

# 2. Copy the environment template
cp .env.example .env

# 3. Build and launch all services
docker compose up --build -d

# 4. View API initialization logs
docker compose logs -f api
```

On initial startup, `api` executes migrations and provisions the default administrator account.

### Option 2: Hybrid Local Development (Vite HMR + Containerized Backend)

```bash
docker compose up -d postgres minio api
cd frontend-react
npm install
npm run dev
```

Open <http://localhost:5173>. Vite proxies `/api` and `/health` to <http://localhost:8000>.

### Option 3: Pure Local Python Environment

```bash
python -m venv .venv

# Windows
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
alembic upgrade head
python scripts/bootstrap_admin.py
python -m src.server
```

The Streamlit interface can be started separately with:

```bash
streamlit run frontend/app.py
```

> **Authentication:** Configure local credentials rather than publishing default passwords. Replace hard-coded secrets and use HTTPS before any non-local deployment.

---

## Access Points & Default Credentials

| Service | URL | Default Credentials | Description |
|---|---|---|---|
| **React Clinical App** | <http://localhost:3000> | `admin` / `tbsentinel2026` *(forced reset on first login)* | Modern clinical assessment, history, and user management UI. |
| **FastAPI Swagger Docs** | <http://localhost:8000/docs> | N/A (Bearer JWT) | Interactive API documentation. |
| **MinIO Web Console** | <http://localhost:9001> | `tbsentinel` / `tbsentinel_secret` | CXR image and heatmap storage console. |
| **Streamlit Research UI** | <http://localhost:8501> | `admin` / `tbsentinel2026` | Legacy research benchmark interface. |

> [!IMPORTANT]
> Default credentials are for local evaluation only. Generate strong random secrets and update `SECRET_KEY`, `MINIO_SECRET_KEY`, and `POSTGRES_PASSWORD` before exposing TBSentinel outside an isolated environment.

---

## Testing & Quality Assurance

### Automated Python Tests
Run the comprehensive Pytest suite:

```bash
pytest tests/ -v
```

```bash
pytest tests/ -v
```

### Frontend Type-Checking & Production Build
Verify TypeScript safety and validate the Vite production build:

```bash
cd frontend-react
npm run build
```

### Three-Class Inference Verification
Test the model weights pipeline directly against sample chest radiographs:

```bash
python scripts/verify_inference_3class.py
```

A successful test run does not establish clinical validity, safety, or regulatory approval.

---

## Privacy, Security, and Compliance

- **Keep patient data local:** Do not commit medical images, patient identifiers, clinical records, or sensitive data.
- **Decentralized model training:** Federated learning can reduce raw-image transfer, but model updates may still reveal information.
- **Role-Based access boundaries:** Clinicians are restricted to their own assessments; researchers receive scoped analytic access.
- **Presigned temporary S3 URLs:** MinIO imagery is not exposed publicly; browser URLs are time-limited.
- **Audit logging:** Assessment histories record timestamps, model versions, probability vectors, and clinician notes.
- **Secure the API:** Authenticate access, validate uploads, limit request sizes, and use HTTPS outside local development.
- **Protect secrets:** Store credentials outside source control and rotate any secrets previously committed.
- **Review explanations critically:** Grad-CAM and SHAP outputs aid model inspection but do not prove a prediction or clinically meaningful evidence.
- **Require clinical validation:** Evaluate across independent sites and populations and obtain appropriate clinical, privacy, and regulatory review before real-world use.

---

## Reproducibility Notes

For reproducible experiments, record:

- Dataset source, version, access conditions, and checksum or manifest
- Patient-level train/validation/test split methodology and random seed
- Image preprocessing and augmentation configuration
- Model checkpoint, training configuration, and dependency versions
- Per-class precision, recall, F1-score, ROC-AUC, confusion matrix, and confidence intervals
- Federated client partitioning, aggregation strategy, and communication rounds

Do not compare centralized and federated results unless the data splits, preprocessing, evaluation set, and metric definitions are aligned.

## Citation

If you utilize TBSentinel in academic research or engineering benchmarks, please cite:

```bibtex
@misc{rawat2026tbsentinel,
  title        = {TBSentinel: Federated Multimodal Clinical Decision Support Platform for Chest Radiography Screening using Explainable AI},
  author       = {Rawat, Shashank},
  year         = {2026},
  howpublished = {\url{https://github.com/Shashankrawat1504/TBSentinel}},
  note         = {Open-source research and engineering project}
}
}
```

## License

This project is licensed under the [MIT License](LICENSE) &copy; 2026 Shashank Rawat. Dataset licenses and usage restrictions for TBX11K, RSNA, and other sources remain separate and must be followed independently.

---

<p align="center">
  <sub>TBSentinel is built for research and educational use. All clinical decisions must remain with qualified healthcare professionals.</sub>
</p>
