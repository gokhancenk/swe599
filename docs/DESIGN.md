# System Design & Architecture (SWE 573)

**Project:** Detection of Commercial AI Avatars (SWE 599 — Fall 2026)  
**Author:** Gökhan Cenk Aydın (`2024719132`) · **Advisor:** Assist. Prof. Dr. Berk Gökberk

---

## 1. High-Level System Architecture
The system separates **software engineering & version control (GitHub)** from **heavy media storage (Google Drive)** and **GPU computation (Google Colab T4)**.

```mermaid
flowchart LR
    subgraph Local["Local Dev + GitHub"]
        Manifest["data/manifest.csv + manifest.folds.csv"]
        Sources["data/video_sources.csv (41 YouTube URLs)"]
        Src["src/swe599_avatar/ + app/demo.py"]
        Tests["tests/ (38 CPU tests) + GitHub Actions CI"]
        Results["results/v4_roi_results/ (CSVs & Figures)"]
    end

    subgraph Drive["Google Drive (swe599_data/)"]
        Clips["83 Silent MP4 Clips (clips_83_roi.zip)"]
        Crops["Cached MTCNN Crops (.npz, 224x224)"]
        Weights["Pretrained Checkpoints (Effort, DeMamba)"]
    end

    subgraph Colab["Google Colab (NVIDIA T4 GPU)"]
        Runner["notebooks/colab_runner.ipynb"]
        Preproc["MTCNN Multi-Stream Preprocessor"]
        Legacy["5 Legacy Baselines (2023-2024)"]
        SOTA["2025 Methods (D3, ReStraV-based, Effort, DeMamba)"]
        Fusion["5-Fold Speaker-Disjoint Fusion (LR, MLP, RF)"]
        Demo["2-Tab Gradio Demo (FR-7)"]
    end

    Manifest --> Runner
    Src --> Runner
    Clips --> Preproc --> Crops
    Crops --> Legacy
    Crops --> SOTA
    Weights --> SOTA
    SOTA --> Fusion
    Legacy --> Results
    SOTA --> Results
    Fusion --> Results
    Results --> Demo
    SOTA --> Demo
```

---

## 2. Detector Class Hierarchy
All detectors inherit from a clean abstract base class (`BaseDetector`) so evaluation and demo modules remain model-agnostic (NFR-1). Models are loaded sequentially and unloaded after scoring to stay within 16 GB T4 VRAM (NFR-2).

```mermaid
classDiagram
    class BaseDetector {
        <<abstract>>
        +str name
        +str family
        +str modality
        +load() None
        +predict_clip(frames) DetectorResult
        +unload() None
    }
    class DetectorResult {
        +float fake_prob
        +float raw_score
        +float latency_s
        +dict diagnostics
    }
    class LegacyHFDetector {
        +str repo_id
        +str modality
        +predict_clip(frames) DetectorResult
    }
    class D3Detector {
        +str backbone
        +str polarity
        +predict_clip(frames) DetectorResult
    }
    class ReStraVDetector {
        +str backbone
        +predict_clip(frames) DetectorResult
    }
    class EffortDetector {
        +str variant
        +str checkpoint_path
        +predict_clip(frames) DetectorResult
    }
    class DeMambaDetector {
        +str checkpoint_path
        +predict_clip(frames) DetectorResult
    }

    BaseDetector <|-- LegacyHFDetector
    BaseDetector <|-- D3Detector
    BaseDetector <|-- ReStraVDetector
    BaseDetector <|-- EffortDetector
    BaseDetector <|-- DeMambaDetector
    BaseDetector --> DetectorResult
```

---

## 3. Multi-Stream Preprocessing & ROI Face Selection
Each clip is trimmed with FFmpeg into a silent MP4. Six picture-in-picture clips (`v46`, `v52`, `v67`, `v73`, `v74`, `v75`) apply normalized fractional ROI crops (`box:left:top:right:bottom`) before face detection so the real webcam overlay is excluded and the intended face is evaluated.

From each clip, MTCNN (`224x224`, 25% margin) produces three cached streams:
1. **8 uniform 2D frames** across the full clip (face detected per frame) for image models (`SigLIP2`, `ViT`, `ViTv2`, `Effort`).
2. **16 frames (stride 2)** from the clip midpoint (5-frame median bounding box) for `VideoMAE-B` and `DeMamba`.
3. **32 consecutive frames** from the clip midpoint (5-frame median bounding box) for `VideoMAE-L`, `D3`, and `ReStraV`-based features.

Both a 2D verification grid (`mtcnn_verification_grid.png`) and a 32-frame temporal grid (`temporal_32_grid.png`) are exported and inspected visually prior to accepting benchmark metrics.

---

## 4. End-to-End Interactive Demo Sequence

```mermaid
sequenceDiagram
    actor User as Evaluator / Visitor
    participant UI as 2-Tab Gradio Demo
    participant Cache as v4_roi_results/ (Cached T4)
    participant MTCNN as MTCNN Preprocessor
    participant Models as D3 + ReStraV + Effort FF++
    participant RF as 7D RF Fusion

    alt Tab 1: Twin Challenge or Tab 2 Cached Preset
        User->>UI: Guess Real/AI or select preset MP4
        UI->>Cache: Lookup held-out fold scores & 32-frame series
        Cache-->>UI: Return ground truth, detector table & traces
        UI-->>User: Render verdict, twin reveal & temporal plots
    else Tab 2: Live Custom MP4 Upload (Colab T4)
        User->>UI: Upload MP4 clip (cached mode unchecked)
        UI->>MTCNN: Extract 8x 2D frames & 32 contiguous frames
        MTCNN-->>UI: Return face strip & crops
        UI->>Models: Run D3 (avatar), ReStraV-based, Effort FF++
        Models-->>UI: Return 6 D3 features, angles & Effort score
        UI->>RF: Fit 7D RF on full benchmark & predict
        RF-->>UI: Final Avatar probability
        UI-->>User: Render live verdict, table, plot & JSON report
    end
```

---

## 5. Speaker-Disjoint Evaluation Protocol
Because every one of the **31 speakers** appears in both authentic and AI avatar clips, random clip-level splits would leak speaker identity:

- All fusion classifiers (`LR`, `MLP`, `RF`) use deterministic **5-fold speaker-disjoint `GroupKFold`** saved in `data/manifest.folds.csv` (maximum 1 fold per `speaker_id`).
- Feature scaling for `LR` and `MLP` is fitted strictly inside each training fold.
- Primary comparison metrics are **ROC-AUC** and **Accuracy / Precision / Recall / F1 at the fixed `0.50` threshold**; post-hoc optimal thresholds are treated as exploratory only.
- Confidence intervals and paired comparisons (`Fusion` vs. `D3`) use **10,000 speaker-clustered bootstrap resamples** (seed `42`), keeping all clips of each sampled speaker together.
