# SWE 599 — Detection of Commercial AI Avatars

> **Boğaziçi University — M.S. in Software Engineering (Fall 2026)**  
> **Student:** Gökhan Cenk Aydın (2024719132) · **Advisor:** Assist. Prof. Dr. Berk Gökberk

A modular, reproducible deepfake forensic evaluation and detection system focused on **modern commercial AI avatars** (digital twins from HeyGen, Synthesia, VEED AI, Creatify Aurora, Seedance, Higgsfield, etc.).

## Benchmark
The final manifest contains **83 clips (43 avatars and 40 real clips)** from 31 identity-matched speakers. All clips participate in the same evaluation. Each speaker belongs to one of five folds. We report both D3 polarities. Optimized thresholds are exploratory because they use all labels.

The [video source list](data/video_sources.csv) links each of the 41 YouTube videos to its channel and clip IDs. Titles and channel details were retrieved from YouTube oEmbed on December 20, 2026. Use the clip IDs in the [manifest](data/manifest.csv) to find the exact start and end times in seconds.

The [v4 results](results/v4_roi_results/) use the speaker assignments in [manifest.folds.csv](data/manifest.folds.csv). Five-fold runs automatically reuse this adjacent file to avoid changes in GroupKFold tie ordering across environments. The random forest draws uniform bootstrap samples and applies inverse-frequency class weights when fitting each tree. To replay the non-FFT fusion models without a GPU, use a separate output directory.

```bash
swe599 fuse --manifest data/manifest.csv --data-dir scratch --features-json results/v4_roi_results/temporal_features.json --output-dir scratch/replay --classifier rf --no-fft
```

## Evaluated Methods
| Family | Method | Year / Venue | Core Forensic Signal |
|---|---|---|---|
| Legacy Baselines | SigLIP2, ViT, ViTv2, VideoMAE-B/L | 2023–2024 | Pretrained 2D/3D face-swap & AI-image checkpoints |
| 2025 SOTA | **D3** | ICCV 2025 | Training-free second-order temporal feature differences (CLIP/XCLIP) |
| 2025 SOTA | **ReStraV** | NeurIPS 2025 | Perceptual straightening / trajectory curvature in DINOv2 space |
| 2025 SOTA | **Effort** | ICML 2025 | SVD orthogonal subspace decomposition on CLIP |
| 2025 SOTA | **DeMamba** | 2025 (GenVideo) | Detail Mamba spatiotemporal consistency *(evaluated on T4)* |
| Proposed | **Avatar Forensics Fusion** | SWE 599 | D3 dynamics + Effort FF++ with temporal and FFT ablations (speaker-disjoint 5-fold CV) |

## Repository Structure
```text
swe599/
├── .github/workflows/ci.yml   # Automated linting (ruff) & unit tests (pytest)
├── docs/                      # SWE 573 SRS, Design & UML/Mermaid diagrams, User Scenarios, Mockups
├── reports/                   # Work Plan, Progress Report, Final Report + Turnitin PDF, A0 Poster PDF
├── data/                      # manifest.csv, manifest.folds.csv, video_sources.csv (no binaries)
├── results/v4_roi_results/    # Final verified 83-clip benchmark CSVs, folds, and 300 DPI figures
├── src/swe599_avatar/         # Modular Python package (ingestion, preprocessing, detectors, fusion, evaluation)
├── app/                       # 2-Tab interactive Gradio demo interface (FR-7)
├── notebooks/                 # Thin Google Colab GPU runner notebooks
└── tests/                     # Fast CPU unit tests (39 tests)
```

## Colab + Google Drive + GitHub Workflow
Code, tests, documentation, and lightweight CSV/PNG metrics live in **GitHub**. Large binary media (`raw_videos/`, `clips/`, `crops/`, `weights/`) live in **Google Drive** (`MyDrive/swe599_data/`).

1. Use the corrected `clips_83_roi.zip` in `MyDrive/swe599_data/` or upload it when prompted by [the T4 runner](notebooks/colab_runner.ipynb). To rebuild the archive, run the commands below in a fresh data directory with the raw videos available under `raw_videos/`. Use FFmpeg and install yt-dlp if downloads are needed.
2. Run cells 1–3. The runner validates the bundled manifest, extracts into an isolated runtime directory and runs all detectors, fusion classifiers, FFT ablations and plots. The results archive includes 2D and temporal verification grids. Inspect both before using the scores.
3. Extract `v4_roi_results.zip` into `results/v4_roi_results/`. Use the fourth cell only for an optional public demo. For local cached predictions install Gradio, then run `python app/demo.py --data-dir /path/to/data`. The demo uses held-out fold scores for presets. For a new upload the live RF is fitted on the full benchmark.
4. Regenerate figures with `swe599 plot --results-dir results/v4_roi_results`. Speaker intervals use 10,000 resamples of saved scores with seed 42. They condition on fitted models. Generator AUCs use every real clip as the common control group.

```bash
swe599 ingest --manifest data/manifest.csv --data-dir /path/to/data
python -m swe599_avatar.bundle clips_83_roi.zip /path/to/data --pack
```

The normalized ROI format is `box:left:top:right:bottom`. Keep the generated `.trim` files with clips. Restoring the archive via `python -m swe599_avatar.bundle clips_83_roi.zip /path/to/fresh/data` also creates them. The old 84-clip archive contains uncorrected clips.

## Quickstart (Local Development)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check src tests app
swe599 manifest-stats --manifest data/manifest.csv
```

## SWE 573 Documentation
- [Software Requirements Specification (SRS)](docs/SRS.md)
- [System Design & Architecture Diagrams](docs/DESIGN.md)
- [User Scenarios & Use Cases](docs/USER_SCENARIOS.md)
- [Interactive Demo UI Mockups](docs/MOCKUPS.md)
- [Contributing Guidelines](CONTRIBUTING.md)
