# System Design & Architecture (SWE 573)

## 1. High-Level System Architecture
The system separates **software engineering & version control (GitHub)** from **heavy media storage (Google Drive)** and **GPU computation (Google Colab T4)**.

```mermaid
flowchart LR
    subgraph Local["Local Dev + GitHub"]
        Manifest["data/manifest.csv"]
        Src["src/swe599_avatar/"]
        Tests["tests/ + GitHub Actions CI"]
    end

    subgraph Drive["Google Drive (swe599_data/)"]
        Clips["100 Standardized MP4 Clips"]
        Crops["Cached MTCNN Crops (224x224)"]
        Weights["2025 Pretrained Weights"]
    end

    subgraph Colab["Google Colab (NVIDIA T4 GPU)"]
        Runner["notebooks/colab_runner.ipynb"]
        Preproc["MTCNN Dual-Stream Preprocessor"]
        Legacy["Legacy Baselines (2023-2024)"]
        SOTA["2025 SOTA (D3, ReStraV, Effort, DeMamba)"]
        Fusion["Avatar Fusion + Speaker-Disjoint CV"]
        Demo["Gradio Live Demo (FR-7)"]
    end

    Manifest --> Runner
    Src --> Runner
    Clips --> Preproc --> Crops
    Crops --> Legacy
    Crops --> SOTA
    Weights --> SOTA
    Legacy --> Fusion
    SOTA --> Fusion
    SOTA --> Demo
    Fusion --> Demo
```

---

## 2. Detector Class Hierarchy
All detectors inherit from a clean abstract base class (`BaseDetector`) so evaluation, robustness, and demo modules remain completely model-agnostic (NFR-1).

```mermaid
classDiagram
    class BaseDetector {
        <<abstract>>
        +str name
        +str family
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
        +compute_second_order_diff(embeddings) Tensor
        +predict_clip(frames) DetectorResult
    }
    class ReStraVDetector {
        +str dino_backbone
        +compute_curvature(embeddings) dict
        +predict_clip(frames) DetectorResult
    }
    class EffortDetector {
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

## 3. End-to-End Inference & Demo Sequence

```mermaid
sequenceDiagram
    actor User as Evaluator / User
    participant UI as Gradio Web Demo
    participant MTCNN as Face Preprocessor
    participant D3 as D3 (ICCV 2025)
    participant RS as ReStraV (NeurIPS 2025)
    participant Fuse as Avatar Fusion Model

    User->>UI: Upload MP4 clip (or select sample)
    UI->>MTCNN: Extract stabilized 224x224 face sequence
    MTCNN-->>UI: Return face preview & 32 contiguous frames
    UI->>D3: Run second-order temporal dynamics
    D3-->>UI: Return D3 score + temporal acceleration series
    UI->>RS: Run DINOv2 trajectory curvature
    RS-->>UI: Return ReStraV curvature features + step angles
    UI->>Fuse: Combine multi-cue feature vector
    Fuse-->>UI: Final Avatar Probability & Confidence
    UI-->>User: Render Verdict + Legacy vs 2025 Table + Curvature Plot
```

---

## 4. Speaker-Disjoint Evaluation Protocol
Because each speaker appears in both **authentic** and **AI avatar** clips (identity-matched twins), random clip-level train/test splits would cause severe identity leakage.

- All supervised fusion/adaptation experiments strictly use **GroupKFold (5-Fold, grouped by `speaker_id`)**.
- Threshold calibration for zero-shot detectors is reported both at default operating points and via out-of-fold ROC-AUC / Youden-optimal threshold.
- Every clip's MTCNN face crop is visually verified in a contact grid prior to benchmarking to prevent background/subtitle false positives (as identified in Phase-1 clips `v04_a` and `v04_b`).
