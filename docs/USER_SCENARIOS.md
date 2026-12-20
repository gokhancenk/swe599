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
- **Precondition:** Gradio app (`app/demo.py`) is launched locally (cached T4 diagnostics, works offline) or on Google Colab T4 (`--share` for live custom uploads).
- **Main Flow — Tab 1 (*Can YOU Beat the Detector?*):**
  1. Visitor watches a clean `448x448` face-cropped mystery clip (no YouTube text or model spoilers) and clicks **Real Human** or **AI Avatar**.
  2. App reveals the ground truth, held-out speaker 7D RF verdict, a multi-detector comparison table, 32-frame D3 & ReStraV plots, and the **Paired Twin** clip of the same speaker.
- **Main Flow — Tab 2 (*Live Forensic Pipeline*):**
  1. Visitor picks a labeled preset clip (instant cached mode) or uploads a custom MP4 clip (live T4 mode).
  2. App displays a 4-frame face preview strip, detector verdict & comparison table, temporal trajectory plots, and structured forensic JSON output.
- **Exception Flow:** If live inference is requested on a CPU-only laptop without PyTorch/CUDA dependencies, the UI shows a friendly warning explaining how to use cached mode locally or Colab T4 for live uploads.
