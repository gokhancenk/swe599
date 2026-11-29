# Software Requirements Specification (SRS)

**Project:** Detection of Commercial AI Avatars (SWE 599 — Fall 2026)  
**Author:** Gökhan Cenk Aydın · **Advisor:** Prof. Berk Gökberk  
**Document Standard:** Adapted from IEEE 830 / Boğaziçi University SWE 573

---

## 1. Purpose & Scope
This document specifies the functional and non-functional requirements for an end-to-end **Commercial AI Avatar Deepfake Detection & Evaluation System**. The system ingests identity-matched authentic and synthetic talking-head clips (target: ~100 clips — 50 AI avatars and 50 authentic controls), performs face-centered dual-stream preprocessing, evaluates both legacy (2023–2024) and state-of-the-art 2025 AI-video forensic methods, supports speaker-disjoint cross-validated fusion and robustness testing, and exposes an interactive demo interface for live verification.

## 2. Stakeholders & User Classes
- **Forensic Researcher / Developer:** Curates `data/manifest.csv`, executes benchmark & ablation pipelines on Google Colab T4, inspects error cases and robustness curves.
- **Poster / Live Demo Evaluator (Faculty & Peers):** Uploads short talking-head MP4 clips (or selects preloaded samples) via the web demo to inspect real-vs-avatar predictions and temporal diagnostic plots.

## 3. Functional Requirements
| ID | Name | Specification | Priority |
|---|---|---|---|
| **FR-1** | Manifest-Driven Video Ingestion | The system shall read `data/manifest.csv`, download public YouTube sources via `yt-dlp`, trim exact timestamps with FFmpeg, apply spatial ROI crops (`full`, `left`, `right`, `bottom`), and output standardized visual-only MP4 clips. | Must |
| **FR-2** | Face Detection & Dual-Stream Cropping | The system shall detect faces using confidence-prioritized MTCNN (`224x224`, 25% margin) and extract both uniformly spaced 2D frames and stabilized contiguous 3D/temporal sequences, plus a visual verification contact sheet. | Must |
| **FR-3** | Multi-Generation Model Inference | The system shall provide a unified detector interface supporting: (a) 2023–2024 legacy baselines (`SigLIP2`, `ViT`, `ViTv2`, `VideoMAE-B/L`), and (b) 2025 SOTA methods (**D3** ICCV'25, **ReStraV** NeurIPS'25, **Effort** ICML'25, and **DeMamba**). | Must |
| **FR-4** | Speaker-Disjoint Fusion & Adaptation | The system shall combine temporal geometric features (ReStraV curvature + D3 second-order dynamics + optional facial/frequency cues) using **speaker-disjoint K-Fold cross-validation** so no speaker identity leaks between training and test folds. | Must |
| **FR-5** | Robustness Evaluation | The system shall evaluate detector degradation under realistic social-media perturbations, including H.264 re-encoding (CRF 23/32/40) and resolution downscaling. | Should |
| **FR-6** | Evaluation & Artifact Logging | The system shall compute Accuracy, Precision, Recall, F1, ROC-AUC, Optimal-Threshold F1, and per-clip latency, exporting reproducible CSV summaries and publication-ready PNG figures. | Must |
| **FR-7** | Interactive Demo Interface | The system shall provide a Gradio web UI accepting user-uploaded MP4 videos (or preloaded demo clips), displaying the cropped face, Legacy vs. 2025 SOTA fake probabilities, and a frame-level temporal curvature/dynamics chart. | Must |

## 4. Non-Functional Requirements
| ID | Category | Specification |
|---|---|---|
| **NFR-1** | Modularity & Extensibility | Adding a new detector shall require implementing only the `BaseDetector` interface without modifying preprocessing or evaluation modules. |
| **NFR-2** | Resource Efficiency (T4 GPU) | All inference and feature extraction stages shall run within NVIDIA Tesla T4 (16 GB VRAM) and standard Colab RAM limits using sequential model loading and explicit memory cleanup. |
| **NFR-3** | Reproducibility | All preprocessing outputs, random seeds, speaker-disjoint fold splits, and manifest versions shall be deterministic and version-controlled. |
| **NFR-4** | CI/CD & Testability | Core Python modules shall pass automated `ruff` linting and CPU-based `pytest` unit tests via GitHub Actions on every Pull Request. |
| **NFR-5** | Ethical Data Handling | Only publicly available video sources (e.g., public YouTube demonstrations/reviews) shall be collected; no private/non-consensual media shall be stored or redistributed in GitHub. |

## 5. External Interface Requirements
- **CLI Interface (`swe599`):** Subcommands for `manifest-stats`, `ingest`, `preprocess`, `evaluate`, `fuse`, and `robustness`.
- **Storage Boundary:** Code, manifest, and lightweight metrics in GitHub; binary `.mp4`, face crops, and large `.pt` checkpoints in Google Drive (`MyDrive/swe599_data/`).
- **Web Demo UI:** Browser-accessible Gradio app (`app/demo.py`) runnable both locally and via Colab `--share` tunnel.
