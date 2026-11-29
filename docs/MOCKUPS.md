# Interactive Demo UI Mockups (FR-7)

Target framework: **Gradio** (`app/demo.py`) — deployable locally or via Google Colab T4 public share link for the mandatory physical Poster & Demo session.

## 1. Main Analysis Screen Wireframe

```text
+------------------------------------------------------------------------------+
|  SWE 599: Commercial AI Avatar Deepfake Detector (2025 SOTA Forensics)       |
|  Compare Legacy Face-Swap Models vs. D3 (ICCV'25), ReStraV (NeurIPS'25)      |
+------------------------------------------------------------------------------+
|                                       |                                      |
|  [ 1. INPUT VIDEO ]                   |  [ 3. DETECTION VERDICT ]            |
|  +---------------------------------+  |  +--------------------------------+  |
|  |   Drop MP4 Video Here (5-20s)   |  |  |  VERDICT: AI AVATAR (87.4%)    |  |
|  |         or Click to Browse      |  |  |  Confidence: High | Time: 2.1s |  |
|  +---------------------------------+  |  +--------------------------------+  |
|                                       |                                      |
|  Quick Samples:                       |  [ 4. MODEL COMPARISON TABLE ]       |
|  [Real: Speaker A] [HeyGen Avatar V]  |  Model             | Family | P(Fake)|
|  [Synthesia]       [VEED AI]          |  ------------------+--------+------- |
|                                       |  SigLIP2_2D        | Legacy |  0.02  |
|  Options:                             |  VideoMAE_B        | Legacy |  0.06  |
|  [x] Run Legacy Baselines (2024)      |  D3 (ICCV'25)      | 2025   |  0.81  |
|  [x] Run 2025 SOTA (D3 + ReStraV)     |  ReStraV (NeurIPS) | 2025   |  0.86  |
|                                       |  Avatar Fusion     | Ours   |  0.87  |
|  [ ======= ANALYZE VIDEO ======= ]    |                                      |
|                                       |                                      |
|  [ 2. MTCNN FACE PREVIEW (224x224) ]  |  [ 5. TEMPORAL DIAGNOSTICS PLOT ]    |
|  +-------+ +-------+ +-------+        |  Curvature / 2nd-Order Acceleration  |
|  | f_01  | | f_16  | | f_32  |        |  1.0 |    /\      /\                 |
|  +-------+ +-------+ +-------+        |  0.5 | /\/  \  /\/  \___  (Clip)     |
|  Face Capture: 32/32 frames (100%)    |  0.0 +---------------------> Frame   |
+------------------------------------------------------------------------------+
```

## 2. UI State Flow

```mermaid
flowchart LR
    Idle["Idle / Sample Selected"] --> Upload["Video Uploaded (MP4)"]
    Upload --> FaceCheck{"MTCNN Face Found?"}
    FaceCheck -- No --> Error["Show Friendly Warning: No Frontal Face Detected"]
    FaceCheck -- Yes --> Run["Run Selected Detectors (T4 GPU)"]
    Run --> Results["Display Verdict + Table + Curvature Plot"]
```
