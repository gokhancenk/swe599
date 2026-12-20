# User Scenarios & Use Cases (SWE 573)

**Project:** Detection of Commercial AI Avatars (SWE 599 — Fall 2026)  
**Author:** Gökhan Cenk Aydın (`2024719132`) · **Advisor:** Assist. Prof. Dr. Berk Gökberk

---

## UC-1: Manifest-Driven Dataset Ingestion & ROI Trimming (FR-1)
- **Actor:** Researcher
- **Precondition:** Public YouTube links with start/end timestamps, `speaker_id`, `label`, `generator`, and optional `roi_crop` (`full` or `box:left:top:right:bottom`) are listed in `data/manifest.csv` and documented in `data/video_sources.csv`.
- **Main Flow:**
  1. Researcher runs `swe599 manifest-stats --manifest data/manifest.csv` to verify class balance (`43` fake / `40` real), speaker pairing (`31/31`), and generator counts.
  2. Researcher runs `swe599 ingest --manifest data/manifest.csv --data-dir <data_dir>` to download only missing source videos via `yt-dlp` and trim/crop silent MP4 clips via FFmpeg.
  3. Existing clips with matching `.trim` signatures are skipped automatically (idempotent execution).
  4. Researcher packs verified clips for Colab using `python -m swe599_avatar.bundle clips_83_roi.zip <data_dir> --pack`.
- **Postcondition:** All 83 standardized silent clips exist under `clips/{real,fake}/<clip_id>.mp4` with verified durations and ROI framing.

## UC-2: Face Cropping & Dual-Grid Visual Verification (FR-2)
- **Actor:** Researcher
- **Precondition:** `clips_83_roi.zip` is uploaded to Google Drive (`MyDrive/swe599_data/`).
- **Main Flow:**
  1. Researcher runs `swe599 preprocess` (or Cells 1–3 of `notebooks/colab_runner.ipynb`) on Google Colab T4.
  2. Confidence-prioritized MTCNN crops `224x224` faces (25% margin) for 8 uniform 2D frames and 16-/32-frame stabilized temporal sequences, caching `.npz` archives.
  3. System generates `mtcnn_verification_grid.png` (2D) and `temporal_32_grid.png` (temporal) plus `preprocessing_report.csv`.
  4. Researcher visually inspects both contact sheets to verify no webcam PiP face or overlay leaked into the crops.
- **Exception Flow:** If an unintended face appears (e.g., PiP webcam overlay as in `v46`, `v52`, `v67`, `v73`, `v74`, `v75`), a normalized `box:` ROI crop is added to `data/manifest.csv` and those clips are re-trimmed and re-verified.

## UC-3: End-to-End Benchmark, Fusion & Figure Generation (FR-3, FR-4, FR-6)
- **Actor:** Researcher
- **Precondition:** Verified `.npz` face crops and pretrained weights (`effort_ffpp.pth`, `effort_genimage.pth`, `demamba_genvideo100k.pth`) are available in Colab runtime.
- **Main Flow:**
  1. Researcher runs `swe599 run-all` (or individual `evaluate`, `fuse`, and `plot` commands) on Colab T4.
  2. Detectors run sequentially within 16 GB VRAM, logging `benchmark_summary.csv`, `clip_level_results.csv`, and `temporal_features.json`.
  3. Speaker-disjoint 5-fold `GroupKFold` (`data/manifest.folds.csv`) trains and evaluates `LR`, `MLP`, and `RF` across 6 feature sets, saving `fusion_summary.csv` and `fusion_oof_predictions.csv`.
  4. `swe599 plot` exports 300 DPI PDF/PNG figures and speaker-clustered bootstrap statistics (`results/v4_roi_results/figures/`).
  5. Non-FFT `LR` and `RF` fusion models can be replayed deterministically on a local CPU with `swe599 fuse --no-fft`.

## UC-4: Robustness Perturbation Testing (FR-5 — Deferred to Future Work)
- **Actor:** Researcher *(Planned Extension)*
- **Status:** Intentionally excluded from active SWE 599 scope and documented under Future Work in the final report.
- **Planned Flow:** Record controlled same-script, same-frame-rate real/avatar pairs and evaluate degradation across H.264 CRF levels and resolution downscaling.

## UC-5: Live Poster Session Interactive Demo (FR-7)
- **Actor:** Poster Session Visitor / Faculty Evaluator
- **Precondition:** Gradio app (`app/demo.py`) is launched locally (works offline once weights are cached) or on Google Colab T4 (`--share`).
- **Main Flow — Tab 1 (*Can YOU Beat the Detector?*):**
  1. Visitor clicks any **`Speaker 1–31`** button (serving Real or AI Twin with 50/50 probability) or **`Random Speaker`** (non-repeating cycle across all 31 speakers / 62 clips).
  2. Visitor watches the clean `448x448` face-cropped clip and clicks **Real Human** or **AI Avatar**.
  3. App reveals the ground truth, detector comparison table (`Fusion · 2D RF`, `7D RF`, `2D LR`, `D3`, `Effort FF++`, `ReStraV`, `VideoMAE-B`, `SigLIP2`), 32-frame temporal plots, and the **Paired Twin** clip of the same speaker.
- **Main Flow — Tab 2 (*Live Forensic Pipeline*):**
  1. Visitor selects a playable preset MP4 from the dropdown or uploads a custom MP4 / webcam recording and clicks **Run Live Pipeline**.
  2. UI streams 5 stages live on screen: **1. MTCNN 32-frame cropped face video + 4-frame strip → 2. D3 curve → 3. ReStraV curve → 4. Effort FF++ → 5. Fusion (`2D RF`, `7D RF`, `2D LR`)**.
- **Exception Flow:** If ML dependencies (`torch`, `transformers`, `facenet-pytorch`) are missing, the UI displays a clear installation message rather than crashing.
