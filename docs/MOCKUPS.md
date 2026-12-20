# Interactive Demo UI Mockups (FR-7)

**Framework:** Gradio (`app/demo.py`) — runs locally on CPU (offline once model weights are cached) or on Google Colab T4 (`--share`) during the poster & demo session.

---

## 1. Tab 1 — `🎯 Can YOU Beat the Detector?` (31-Speaker 1:1 Twin Challenge)

```text
+------------------------------------------------------------------------------+
|  SWE 599 — Commercial AI Avatar Forensics Demo                               |
|  Compare your guess with the detector. Scores >= 0.50 indicate an avatar.    |
+------------------------------------------------------------------------------+
|  [ 🎯 Can YOU Beat the Detector? ]  [ 🔬 Live Forensic Pipeline ]            |
|  Pick a speaker (1–31) — 50/50 Real or AI Twin:                              |
|  [Speaker 1] [Speaker 2] ... [Speaker 8]  ...  [Speaker 31]                  |
+--------------------------------------+---------------------------------------+
|  Mystery Clip (448x448 face crop)    |  Result Banner                        |
|  +--------------------------------+  |  ✅ You got it right!                 |
|  |   Silent face-cropped MP4      |  |  - Ground Truth: Real Human (v09_a)   |
|  |   (no YouTube text spoilers)   |  |  - D3 Volatility: 0.478               |
|  +--------------------------------+  |                                       |
|                                      |  Detector Comparison Table            |
|  [👤 Real Human] [🤖 AI Avatar]      |  Detector         | Score | Thr | Call|
|  [🎲 Random Speaker]                 |  -----------------+-------+-----+-----|
|                                      |  Fusion · 2D RF   | 0.436 | 0.5 | Real|
|  👯 Paired Twin (Same Speaker)       |  Fusion · 7D RF   | 0.417 | 0.5 | Real|
|  +--------------------------------+  |  Fusion · 2D LR   | 0.452 | 0.5 | Real|
|  |   Revealed twin clip (v07)     |  |  D3 / Effort / RS | ...   | 0.5 | ... |
|  +--------------------------------+  |                                       |
|                                      |  32-Frame Temporal Forensics Plot     |
|                                      |  [D3 2nd-Order Accel] [ReStraV Angle] |
+--------------------------------------+---------------------------------------+
```

---

## 2. Tab 2 — `🔬 Live Forensic Pipeline` (5-Stage Streaming Analysis)

```text
+--------------------------------------+---------------------------------------+
|  Preset MP4 Dropdown / Custom Upload |  Live 5-Stage Progress Checklist      |
|  [ [FAKE - HeyGen] Speaker (v07) v ] |  ✅ 1. MTCNN face cropping            |
|                                      |  ✅ 2. D3 temporal acceleration       |
|  1. Input Video (Playable / Upload / |  ✅ 3. ReStraV-based curvature        |
|     Webcam Recording)                |  ✅ 4. Effort FF++ spatial SVD        |
|  +--------------------------------+  |  ✅ 5. Spatio-Temporal Fusion         |
|  |   Playable MP4 or Webcam Clip  |  |                                       |
|  +--------------------------------+  |  4. Model Predictions Table           |
|  [ 🔍 Run Live Pipeline ]            |  Detector         | Score | Thr | Call|
|                                      |  -----------------+-------+-----+-----|
|  2. MTCNN Cropped Face Video (32f)   |  Fusion · 2D RF   | ...   | 0.5 | ... |
|  +--------------------------------+  |  Fusion · 7D RF   | ...   | 0.5 | ... |
|  |   Stabilized 224x224 Face MP4  |  |  D3 / Effort / RS | ...   | 0.5 | ... |
|  +--------------------------------+  |                                       |
|                                      |  5. Temporal Trajectory Diagnostics   |
|  3. MTCNN 4-Frame Face Strip         |  [D3 2nd-Order Accel] [ReStraV Angle] |
|  [f1] [f2] [f3] [f4]                 |                                       |
+--------------------------------------+---------------------------------------+
```

---

## 3. UI State Flow

```mermaid
flowchart LR
    Start["Select Tab"] --> T1["Tab 1: 31-Speaker Twin Challenge"]
    Start --> T2["Tab 2: Live 5-Stage Forensic Pipeline"]

    T1 --> Pick["Click Speaker 1–31 (50/50) or Random Unseen Speaker"]
    Pick --> Guess["Guess Real Human / AI Avatar"]
    Guess --> Reveal["Show Ground Truth + 8-Model Table + Temporal Plot + Twin Clip"]

    T2 --> Input["Select Playable Preset MP4 or Upload / Record Webcam"]
    Input --> S1["Stage 1: MTCNN -> Stream Cropped Face Video + 4-Frame Strip"]
    S1 --> S2["Stage 2: D3 -> Stream D3 Score & Acceleration Curve"]
    S2 --> S3["Stage 3: ReStraV -> Stream Curvature Score & Turning-Angle Curve"]
    S3 --> S4["Stage 4: Effort FF++ -> Stream Spatial Face Score"]
    S4 --> S5["Stage 5: Fusion (2D RF, 7D RF, 2D LR) -> Final Complete Table"]
```
