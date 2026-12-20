# Software Requirements Specification (SRS)

**Project:** Detection of Commercial AI Avatars (SWE 599 — Fall 2026)  
**Author:** Gökhan Cenk Aydın (`2024719132`) · **Advisor:** Assist. Prof. Dr. Berk Gökberk  
**Document Standard:** Adapted from IEEE 830 / Boğaziçi University SWE 573

---

## 1. Purpose & Scope
This document specifies the functional and non-functional requirements for an end-to-end **Commercial AI Avatar Deepfake Detection & Evaluation System**. The system ingests an identity-matched benchmark of **83 public talking-head clips** (**43 commercial AI avatars** and **40 authentic human clips** across **31 paired speakers** and **41 YouTube videos**), performs face-centered multi-stream preprocessing, evaluates both legacy (2023–2024) checkpoints and 2025 AI-video forensic methods (and face-crop adaptations), runs speaker-disjoint cross-validated fusion, and exposes an interactive 2-tab Gradio demo interface.

## 2. Stakeholders & User Classes
- **Forensic Researcher / Developer:** Curates `data/manifest.csv` and `data/video_sources.csv`, executes ingestion, preprocessing, evaluation, fusion, and plotting pipelines locally or on Google Colab T4, and verifies crop grids and metric artifacts.
- **Poster / Live Demo Evaluator (Faculty & Peers):** Uses the interactive Gradio demo to test human vs. detector accuracy on paired real/avatar clips or inspect frame-level forensic diagnostics on preset or uploaded MP4 clips.

## 3. Functional Requirements
| ID | Name | Specification | Priority | Status |
|---|---|---|---|---|
| **FR-1** | Manifest-Driven Video Ingestion | The system shall read `data/manifest.csv`, download public YouTube sources via `yt-dlp`, trim exact timestamps with FFmpeg, apply spatial ROI crops (`full`, `left`, `right`, `bottom`, or normalized `box:left:top:right:bottom`), and output standardized silent MP4 clips with `.trim` metadata. | Must | Implemented (`83/83` clips verified) |
| **FR-2** | Face Detection & Multi-Stream Cropping | The system shall detect faces using confidence-prioritized MTCNN (`224x224`, 25% margin) and extract 8 uniform 2D frames, a 16-frame stride-2 sequence, and a 32-frame contiguous sequence (using a 5-frame median box for temporal stability), plus 2D and temporal verification contact sheets. | Must | Implemented (`660/664` 2D, `415/415` temporal hits) |
| **FR-3** | Multi-Generation Model Inference | The system shall provide a unified detector interface supporting: (a) 5 legacy Hugging Face baselines (`SigLIP2`, `ViT`, `ViTv2`, `VideoMAE-B`, `VideoMAE-L`), and (b) 2025 forensic models (`D3` in original and avatar directions, `ReStraV`-based mean turning angle, `Effort` FF++ & GenImage, and `DeMamba`). | Must | Implemented (`11` individual rows logged) |
| **FR-4** | Speaker-Disjoint Fusion & Evaluation | The system shall combine temporal and spatial cues (`D3` 6-D dynamics, `ReStraV`-based 22-D features, `Effort` FF++ score, and optional FFT/pixel cues) using **5-fold speaker-disjoint `GroupKFold`** (`data/manifest.folds.csv`) so no speaker leaks across train and test folds. | Must | Implemented (LR, MLP, RF across 6 feature sets) |
| **FR-5** | Robustness Evaluation | The system should evaluate detector degradation under controlled re-encoding (e.g., H.264 CRF levels) and resolution downscaling. | Should | Deferred to Future Work |
| **FR-6** | Evaluation & Artifact Logging | The system shall compute Accuracy, Precision, Recall, F1 (at fixed `0.50` threshold), ROC-AUC, speaker-clustered bootstrap intervals, and per-clip latency, exporting reproducible CSV summaries and 300 DPI figures. | Must | Implemented (`results/v4_roi_results/`) |
| **FR-7** | Interactive Demo Interface | The system shall provide a 2-tab Gradio web UI: (1) a 1:1 Real vs. AI Twin challenge across all 31 speakers (62 clips) with `Speaker 1–31` selectors, `Fusion · 2D RF` / `7D RF` comparison, and Paired Twin Reveal, and (2) a 5-stage live streaming forensic pipeline accepting playable preset MP4s, uploads, or webcam recordings on GPU or local CPU. | Must | Implemented (`app/demo.py`) |

## 4. Non-Functional Requirements
| ID | Category | Specification | Verification |
|---|---|---|---|
| **NFR-1** | Modularity & Extensibility | Adding a new detector shall require implementing only the `BaseDetector` interface without modifying preprocessing or evaluation modules. | All detectors share the same cropping & evaluation pipeline. |
| **NFR-2** | Resource Efficiency (T4 GPU) | All inference and feature extraction stages shall run within NVIDIA Tesla T4 (16 GB VRAM) and standard Colab RAM limits using sequential model loading and explicit cleanup. | Verified end-to-end on Colab T4 (`notebooks/colab_runner.ipynb`). |
| **NFR-3** | Reproducibility | Preprocessing crops, speaker-disjoint folds (`data/manifest.folds.csv`), random seeds, and tabular outputs shall be deterministic and replayable locally without a GPU. | Saved folds and features verified locally for LR and RF. |
| **NFR-4** | CI/CD & Testability | Core Python modules and demo helpers shall pass automated `ruff` linting and CPU-based `pytest` unit tests via GitHub Actions on every push and Pull Request. | `.github/workflows/ci.yml` runs `ruff check src tests app` and `pytest -q` (39 tests). |
| **NFR-5** | Ethical Data Handling | Only publicly available video sources (documented in `data/video_sources.csv`) shall be used; binary videos, crops, and model weights shall remain outside GitHub. | 41 public YouTube links documented; repository holds metadata and lightweight results only. |

## 5. External Interface Requirements
- **CLI Interface (`swe599`):** Subcommands `manifest-stats`, `ingest`, `preprocess`, `evaluate`, `fuse`, `plot`, and `run-all`.
- **Storage Boundary:** Code, manifest, source metadata, documentation, and lightweight CSV/PDF/PNG results live in GitHub; binary `.mp4` clips, `.npz` crops, and `.pth` weights live in Google Drive (`MyDrive/swe599_data/`).
- **Web Demo UI:** Browser-accessible Gradio app (`app/demo.py`) runnable locally (cached Tab 1 + live 5-stage CPU streaming Tab 2) or on Colab T4 (`--share`).
