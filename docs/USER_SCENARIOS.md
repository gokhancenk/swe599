# User Scenarios & Use Cases (SWE 573)

## UC-1: Manifest-Driven Dataset Expansion (FR-1)
- **Actor:** Researcher
- **Precondition:** New YouTube links with start/end timestamps, speaker IDs, generator names, and ROI crops are appended to `data/manifest.csv`.
- **Main Flow:**
  1. Researcher runs `swe599 manifest-stats --manifest data/manifest.csv` to check class balance (Real vs. Fake) and speaker distribution.
  2. Researcher runs `swe599 ingest --manifest data/manifest.csv --out-dir <drive_dir>` to download missing source videos via `yt-dlp` and trim/crop standardized visual-only MP4 clips via FFmpeg.
  3. Existing clips are skipped automatically (idempotent execution).
- **Postcondition:** All 100 clips exist in `clips/{real,fake}/<clip_id>.mp4` with verified duration and resolution.

## UC-2: Face Cropping & Quality Verification (FR-2)
- **Actor:** Researcher
- **Precondition:** Standardized clips are available in Drive.
- **Main Flow:**
  1. Researcher runs `swe599 preprocess` in Colab T4.
  2. MTCNN detects the highest-confidence face with 25% margin and saves 2D uniform crops + 3D/temporal stabilized face sequences.
  3. System generates a contact sheet (`mtcnn_verification_grid.png`) showing one crop per clip.
  4. Researcher inspects the grid to catch subtitle overlays, side-by-side split leaks, or missed faces.
- **Exception Flow:** If a clip fails face detection (`< 90%` capture) or contains heavy subtitle occlusion, it is flagged in `manifest.csv` and re-cropped or replaced.

## UC-3: Cross-Generation Benchmark Evaluation (FR-3, FR-6)
- **Actor:** Researcher
- **Precondition:** Face crops are cached in Drive.
- **Main Flow:**
  1. Researcher executes `swe599 evaluate --models legacy,d3,restrav,effort,demamba` on Colab T4.
  2. Models load sequentially to stay within 16 GB VRAM and log per-clip fake probabilities and latency.
  3. System outputs `benchmark_summary.csv`, `clip_level_results.csv`, ROC curves, and per-generator heatmaps.

## UC-4: Robustness Perturbation Testing (FR-5)
- **Actor:** Researcher
- **Precondition:** Clean 100-clip benchmark results are saved.
- **Main Flow:**
  1. Researcher runs `swe599 robustness --crf 23,32,40 --scales 1.0,0.5`.
  2. System generates perturbed video variants on-the-fly via FFmpeg and evaluates 2025 detectors across degradation levels.
  3. System plots ROC-AUC degradation curves across compression levels.

## UC-5: Live Poster Session Interactive Demo (FR-7)
- **Actor:** Poster Session Visitor / Faculty Evaluator
- **Precondition:** Gradio app (`app/demo.py`) is running on Colab T4 (`--share`) or locally.
- **Main Flow:**
  1. Visitor uploads a short 5–15 s talking-head MP4 video (or clicks a preloaded HeyGen / Synthesia / Real sample).
  2. Visitor clicks **"Analyze Video"**.
  3. Within ~3–5 seconds, the UI displays:
     - Extracted MTCNN face crop preview,
     - Overall Verdict badge (**AI Avatar** vs. **Authentic Human**) with confidence,
     - Comparison table of **Legacy (2024) vs. 2025 SOTA (D3, ReStraV, Effort) vs. Avatar Fusion**,
     - Interactive frame-by-frame **Temporal Curvature & Acceleration Plot** illustrating *why* the clip was flagged.
- **Exception Flow:** If no face is detected in the uploaded video, the UI displays a clear warning message instead of crashing.
