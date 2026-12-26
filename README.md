# TBSentinel

<p align="center">
  <strong>A privacy-aware, federated clinical decision-support platform for chest X-ray screening and explainable AI</strong>
</p>

<p align="center">
  <a href="https://react.dev/"><img src="https://img.shields.io/badge/Frontend-React_19_+_TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React 19 + TypeScript"></a>
  <a href="https://tailwindcss.com/"><img src="https://img.shields.io/badge/Styles-Tailwind_CSS_v4_+_shadcn/ui-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white" alt="Tailwind CSS"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/Deep_Learning-PyTorch_2.5-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.5"></a>
  <a href="https://flower.ai/"><img src="https://img.shields.io/badge/Federated_Learning-Flower-00D2FF?style=for-the-badge" alt="Flower federated learning"></a>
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
- [System Architecture](#system-architecture)
- [Core Technology Stack](#core-technology-stack)
- [Key Clinical Features](#key-clinical-features)
- [Reported Model Benchmarks](#reported-model-benchmarks)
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

---

## Overview

Tuberculosis (TB) and pneumonia represent major global pulmonary health burdens where timely radiological triage can substantially reduce morbidity and transmission. **TBSentinel** is a full-stack, multimodal medical imaging platform built to address key challenges in clinical computer-aided diagnosis:

1. **Multiclass Pulmonary Screening**: Fast triaging of standard chest radiographs (CXR) into **Normal**, **Tuberculosis (TB)**, and **Pneumonia**.
2. **Explainable AI (XAI)**: PyTorch Grad-CAM saliency heatmaps that visually localize anatomical regions of interest (e.g., apical infiltrates, cavitary lesions, consolidations) that influenced the network's prediction.
3. **Privacy-Preserving Federated Learning**: Distributed training via Flower (FedAvg and FedProx), allowing decentralized hospital nodes to collaboratively optimize neural networks without transmitting sensitive patient radiographs off-premise.
4. **Modern Clinical Application Architecture**: Production-grade React 19 single-page application backed by asynchronous FastAPI services, PostgreSQL relational storage, MinIO object storage for DICOM/CXR assets, and JWT authentication with strict Role-Based Access Control (RBAC).

---

## System Architecture

```mermaid
flowchart TD
    User["Clinician / Researcher / Admin Web Browser"]

    subgraph HostPorts ["Host Access Points (localhost)"]
        P3000["Port 3000<br/>React Clinical App"]
        P8000["Port 8000<br/>FastAPI Docs & API"]
        P9001["Port 9001<br/>MinIO Web Console"]
        P9000["Port 9000<br/>S3 Presigned URLs"]
        P8501["Port 8501<br/>Streamlit Research UI"]
    end

    subgraph DockerNet ["Docker Network (tbsentinel_default)"]
        Nginx["tbsentinel-frontend<br/>Nginx SPA + Reverse Proxy"]
        API["tbsentinel-api<br/>FastAPI + PyTorch Engine"]
        DB[(tbsentinel-postgres<br/>PostgreSQL 16)]
        S3[(tbsentinel-minio<br/>S3 Object Storage)]
        Streamlit["tbsentinel-dashboard<br/>Streamlit Legacy UI"]
    end

    User -->|HTTP / SPA| P3000 --> Nginx
    User -->|Direct Swagger| P8000 --> API
    User -->|Direct S3 Console| P9001 --> S3
    User -->|CXR / Heatmap Images| P9000 --> S3
    User -->|Benchmark Verification| P8501 --> Streamlit

    Nginx -->|/api/* and /health proxy| API
    API -->|Async SQLModel / Alembic| DB
    API -->|CXR Ingestion & Presigned URLs| S3
    Streamlit -->|HTTP Client| API
```

---

## Core Technology Stack

| Layer | Technologies | Purpose |
|---|---|---|
| **Frontend** | React 19, TypeScript, Vite, Tailwind CSS v4, shadcn/ui, Recharts, Lucide Icons, TanStack Query | Responsive clinical dashboard, image upload drag-and-drop, interactive Grad-CAM heatmap viewer, history registry, and RBAC admin panel. |
| **API & Business Logic** | FastAPI, Python 3.11, Pydantic v2, Python-Jose (JWT), Passlib / Argon2, Alembic | High-throughput asynchronous REST API, token management, schema migrations, and clinical business logic. |
| **Deep Learning & XAI** | PyTorch 2.5, Torchvision, Albumentations, OpenCV, PyTorch-GradCAM | EfficientNet-B3 multi-class and binary pulmonary classifiers, automated focus zone detection, and saliency heatmaps. |
| **Relational Database** | PostgreSQL 16 (via `asyncpg` + SQLModel) | Persistent storage for users, authentication credentials, clinical assessments, probability vectors, and clinician notes. |
| **Object Storage** | MinIO (High-performance S3-compatible) | Secure bucket storage for ingested CXR radiographs (`cxr-images`) and generated Grad-CAM heatmaps (`gradcam-outputs`) with presigned browser URLs. |
| **Federated Learning** | Flower (`flwr`), NumPy, Hydra | Multi-node federated training simulations with FedAvg and FedProx strategies. |
| **Containerization** | Docker, Docker Compose, Nginx Alpine | One-command full-stack container orchestration with persistent volumes and automated entrypoint migrations. |

---

## Key Clinical Features

### 1. Clinical Dashboard
- **Institutional Metrics**: Real-time KPI cards tracking total assessments, normal scans, detected TB cases, pneumonia cases, and average model confidence.
- **Visual Analytics**: Interactive Recharts breakdown of diagnostic distributions across the patient population.
- **Recent Assessments Table**: Quick-access drawer with "Inspect" action to examine recent screening cases.
- **System Telemetry**: Live connectivity indicators for API uptime, model weights loading, and MinIO storage availability.

### 2. New Assessment & Grad-CAM Workflow
- **Validated Image Ingestion**: Drag-and-drop CXR upload supporting PNG, JPEG, and TIFF with client-side format and file size validation.
- **Multi-Class Prediction**: Real-time inference presenting probabilities across Normal, Tuberculosis, and Pneumonia classes with clinical severity badging.
- **Interactive Explainability**: Grad-CAM visual heatmaps highlighting affected lung zones, complete with opacity slider controls, side-by-side mode, and overlay toggles.
- **Clinician Notes Integration**: Structured input allowing medical officers to record preliminary clinical findings and persist assessments directly to PostgreSQL.

### 3. Patient History Registry
- **Comprehensive Audit Trail**: Searchable historical registry filterable by Patient ID, predicted diagnosis, confidence threshold, and date range.
- **Deep Inspection Modal**: Complete assessment modal featuring probability breakdown charts, original and heatmapped radiograph inspection, and live editable clinician notes.
- **Role-Based Scoping**: Clinicians view their own submitted assessments; researchers and institutional admins view institutional screening histories.

### 4. Admin User Management (RBAC)
- **Role-Based Access Control**: Strict multi-tenant permissions (`admin`, `clinician`, `researcher`).
- **User Lifecycle Management**: Non-interactive admin bootstrap on container startup, manual account provisioning, and full name editing.
- **Security Guardrails**: Administrative password reset modal with minimum 10-character enforcement, account suspension/reactivation, and self-lockout prevention.

### 5. Companion Research Dashboard (Streamlit)
- Preserved at port `8501` for researchers and evaluators who wish to cross-reference legacy binary benchmarks, review historical evaluation splits, and inspect offline experiment logs.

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
> Metrics reflect reported validation test splits under specified experimental conditions. Real-world diagnostic accuracy depends heavily on scanner hardware, patient demographics, radiographic projection quality, and comorbidity prevalence.

---

## Repository Structure

```
TBSentinel/
├── .github/workflows/ci.yml         # GitHub Actions continuous integration
├── alembic/                         # Database schema migrations (Alembic)
├── alembic.ini                      # Alembic configuration
├── artifacts/checkpoints/           # Trained PyTorch model weights (.pt)
├── configs/                         # Hydra configuration tree (model, train, fl, xai)
├── docker/
│   ├── Dockerfile.api               # FastAPI + PyTorch runtime image
│   ├── Dockerfile.frontend          # Streamlit legacy interface image
│   ├── Dockerfile.react             # Production React + Nginx multi-stage image
│   ├── entrypoint-api.sh            # Automated DB wait + migration + bootstrap
│   ├── nginx-frontend.conf          # Nginx reverse proxy & SPA routing config
│   └── requirements-api.txt         # Containerized API runtime dependencies
├── docker-compose.yml               # Unified multi-service container orchestration
├── frontend/                        # Streamlit research interface
├── frontend-react/                  # Modern React + Vite + TypeScript application
│   ├── src/
│   │   ├── api/                     # Axios API clients (auth, assessments, users)
│   │   ├── components/              # shadcn/ui primitives, navigation, layout
│   │   ├── pages/                   # Dashboard, NewAssessment, History, Users, Login
│   │   ├── router/                  # Protected routes & RBAC guards
│   │   ├── store/                   # Zustand authentication store
│   │   └── types/                   # TypeScript interfaces & domain schemas
│   ├── package.json
│   └── vite.config.ts
├── scripts/
│   ├── bootstrap_admin.py           # Idempotent non-interactive admin creation
│   ├── create_admin.py              # Interactive admin creation utility
│   ├── evaluate_multiclass_checkpoint.py
│   └── verify_inference_3class.py   # Automated 3-class verification script
├── src/
│   ├── auth/                        # JWT tokens, password hashing, RBAC dependencies
│   ├── db/                          # SQLModel entities (User, Assessment) & session
│   ├── inference/                   # FastAPI endpoints, inference engine, Grad-CAM
│   ├── models/                      # PyTorch EfficientNet-B3 network architectures
│   ├── routers/                     # REST routers (assessments, users, stats)
│   ├── storage.py                   # MinIO S3 client & presigned URL generators
│   └── server.py                    # Unified FastAPI application entry point
├── tests/                           # Pytest suite (API, FL, XAI, DB, Models)
├── .env.example                     # Environment configuration template
├── pyproject.toml                   # Python packaging metadata (PEP 621)
├── requirements.txt                 # Core Python dependencies
└── README.md
```

---

## Getting Started

### Prerequisites

- **Docker Desktop** (Engine 24.0+ and Compose v2) **OR**
- **Python 3.11+** and **Node.js 20+** (for manual local development)
- Git

---

### Option 1: Full-Stack Docker Compose (Recommended)

The entire full-stack environment—PostgreSQL, MinIO, FastAPI, React Frontend, and Streamlit—can be built and launched with a single command.

```bash
# 1. Clone the repository
git clone https://github.com/Shashankrawat1504/TBSentinel.git
cd TBSentinel

# 2. Copy the environment template
cp .env.example .env

# 3. Build and launch all container services
docker compose up --build -d

# 4. View initialization logs
docker compose logs -f api
```

On initial startup, `api` automatically executes database migrations via Alembic and provisions the default administrator account.

---

### Option 2: Hybrid Local Development (Vite HMR + Containerized Backend)

For frontend developers who desire instant Hot Module Replacement (HMR) without local database setup:

```bash
# 1. Start the backend infrastructure in Docker
docker compose up -d postgres minio api

# 2. Start the React development server locally
cd frontend-react
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). Vite's internal proxy automatically routes `/api` and `/health` calls to `http://localhost:8000`.

---

### Option 3: Pure Local Python Environment

```bash
# 1. Setup virtual environment
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env

# 3. Run database migrations
alembic upgrade head

# 4. Bootstrap default admin user
python scripts/bootstrap_admin.py

# 5. Start the FastAPI platform server
python -m src.server
```

---

## Access Points & Default Credentials

| Service | URL | Default Credentials | Description |
|---|---|---|---|
| **React Clinical App** | [http://localhost:3000](http://localhost:3000) | `admin` / `tbsentinel2026` *(Forced reset on first login)* | Modern clinical assessment, history, and user management UI. |
| **FastAPI Swagger Docs** | [http://localhost:8000/docs](http://localhost:8000/docs) | N/A (Bearer JWT) | Interactive OpenAPI documentation for all REST endpoints. |
| **MinIO Web Console** | [http://localhost:9001](http://localhost:9001) | `tbsentinel` / `tbsentinel_secret` | Web storage console for CXR images and heatmaps. |
| **Streamlit Research UI** | [http://localhost:8501](http://localhost:8501) | `admin` / `tbsentinel2026` | Legacy research benchmark interface. |

> [!IMPORTANT]
> **First-Run Credential Hardening**:  
> When TBSentinel is started with default credentials (`tbsentinel2026`), the system automatically activates an account security lock requiring the administrator to define a secure, high-entropy replacement password (minimum 10 characters) immediately upon initial login before accessing clinical data or platform navigation. To provision with a pre-set custom password, configure `TBSENTINEL_ADMIN_PASSWORD` in your `.env` file before running `docker compose up`.

> [!WARNING]
> The default credentials above are for local evaluation only. Before exposing TBSentinel to any non-isolated network, generate strong random secrets (`openssl rand -hex 32`) and update `SECRET_KEY`, `MINIO_SECRET_KEY`, and `POSTGRES_PASSWORD` in your `.env` file.

---

## Testing & Quality Assurance

### Automated Python Tests
Run the comprehensive Pytest suite covering model architecture, Grad-CAM generation, API routes, database models, and federated learning strategies:

```bash
pytest tests/ -v
```

### Frontend Type-Checking & Production Build
Verify TypeScript safety and validate the Vite production compilation:

```bash
cd frontend-react
npm run build
```

### Three-Class Inference Verification
Test the model weights pipeline directly against sample chest radiographs:

```bash
python scripts/verify_inference_3class.py
```

---

## Privacy, Security, and Compliance

- **Decentralized Model Training**: Federated learning allows training updates to be computed locally on hospital edge devices, preventing the centralization of identifiable medical records.
- **Role-Based Access Boundaries**: Clinicians are strictly restricted to their own submitted assessments; researchers possess anonymized aggregate analytic privileges; administrative provisioning is isolated.
- **Presigned Temporary S3 URLs**: Medical imagery stored in MinIO is never exposed publicly; the client browser receives time-limited presigned URLs (default 1 hour expiry) tied to authenticated sessions.
- **Audit Logging**: Assessment histories record timestamps, model versions, probability vectors, and clinician notes in PostgreSQL for institutional auditability.

---

## Citation

If you utilize TBSentinel in academic research or engineering benchmarks, please cite:

```bibtex
@misc{rawat2026tbsentinel,
  title        = {TBSentinel: Federated Multimodal Clinical Decision Support Platform for Chest Radiography Screening using Explainable AI},
  author       = {Rawat, Shashank},
  year         = {2026},
  howpublished = {\url{https://github.com/Shashankrawat1504/TBSentinel}},
  note         = {Open-source research platform}
}
```

---

## License

This project is licensed under the [MIT License](LICENSE) &copy; 2026 Shashank Rawat. Dataset licenses (TBX11K, RSNA) remain separate and must be complied with according to their respective source terms.

<p align="center">
  <sub>TBSentinel is engineered for research and educational advancement. All final medical decisions remain solely with qualified healthcare professionals.</sub>
</p>
