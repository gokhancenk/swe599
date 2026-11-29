# SWE 599 — Detection of Commercial AI Avatars

> **Boğaziçi University — M.S. in Software Engineering (Fall 2026)**  
> **Student:** Gökhan Cenk Aydın (2024719132) · **Advisor:** Prof. Berk Gökberk

A modular, reproducible deepfake forensic evaluation and detection system focused on **modern commercial AI avatars** (digital twins from HeyGen, Synthesia, VEED AI, Creatify Aurora, Seedance, Higgsfield, etc.).

## Motivation & Core Findings
Commercial AI avatar generators synthesize talking-head videos directly from a single portrait or short reference without classical face-swap blending seams. Our Phase-1 pilot study (20 identity-matched clips across 6 commercial generators) demonstrated that 2023–2024 open-source face-swap detectors collapse on commercial AI avatars (ROC-AUC 0.34–0.58, accuracy 35–50%).

Phase 2 scales the benchmark to **~100 identity-matched clips (50 AI avatars + 50 authentic twins)** and evaluates **2025 state-of-the-art AI-video forensic methods** alongside a custom **Avatar-Adapted Multi-Cue Fusion** detector and an interactive **Gradio Demo**.

## Evaluated Methods
| Family | Method | Year / Venue | Core Forensic Signal |
|---|---|---|---|
| Legacy Baselines | SigLIP2, ViT, ViTv2, VideoMAE-B/L | 2023–2024 | Pretrained 2D/3D face-swap & AI-image checkpoints |
| 2025 SOTA | **D3** | ICCV 2025 | Training-free second-order temporal feature differences (CLIP/XCLIP) |
| 2025 SOTA | **ReStraV** | NeurIPS 2025 | Perceptual straightening / trajectory curvature in DINOv2 space |
| 2025 SOTA | **Effort** | ICML 2025 | SVD orthogonal subspace decomposition on CLIP |
| 2025 SOTA | **DeMamba** | 2025 (GenVideo) | Detail Mamba spatiotemporal consistency *(evaluated on T4)* |
| Proposed | **Avatar Forensics Fusion** | SWE 599 | ReStraV curvature + D3 dynamics + facial/frequency cues (Speaker-Disjoint 5-Fold CV) |

## Repository Structure
```text
swe599/
├── .github/workflows/ci.yml   # Automated linting (ruff) & unit tests (pytest)
├── docs/                      # SWE 573 SRS, Design & UML/Mermaid diagrams, User Scenarios, Mockups
├── reports/                   # Work Plan, Progress Report (PDF + LaTeX), Final Report
├── data/manifest.csv          # Identity-matched clip manifest (URLs, timestamps, ROI — no binaries)
├── results/pilot_v2/          # Phase-1 pilot benchmark CSVs and figures
├── src/swe599_avatar/         # Modular Python package (ingestion, preprocessing, detectors, fusion, evaluation)
├── app/                       # Interactive Gradio demo interface (FR-5)
├── notebooks/                 # Thin Google Colab GPU runner notebooks
└── tests/                     # Fast CPU unit tests
```

## Colab + Google Drive + GitHub Workflow
Code, tests, documentation, and lightweight CSV/PNG metrics live in **GitHub**. Large binary media (`raw_videos/`, `clips/`, `crops/`, `weights/`) live in **Google Drive** (`MyDrive/swe599_data/`).

1. Develop & unit-test modules locally under `src/swe599_avatar/`, push via feature branch + PR.
2. Open [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) in Google Colab (T4 GPU).
3. Cell 1 mounts Google Drive and pulls the target GitHub branch (`git pull && pip install -e .`).
4. Cell 2–3 execute CLI commands (`swe599 preprocess`, `swe599 evaluate`) writing artifacts to Drive.

## Quickstart (Local Development)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check src tests
swe599 manifest-stats --manifest data/manifest.csv
```

## SWE 573 Documentation
- [Software Requirements Specification (SRS)](docs/SRS.md)
- [System Design & Architecture Diagrams](docs/DESIGN.md)
- [User Scenarios & Use Cases](docs/USER_SCENARIOS.md)
- [Interactive Demo UI Mockups](docs/MOCKUPS.md)
- [Contributing Guidelines](CONTRIBUTING.md)
