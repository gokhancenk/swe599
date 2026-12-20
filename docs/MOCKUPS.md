# Interactive Demo UI Mockups (FR-7)

**Framework:** Gradio (`app/demo.py`) — runs locally in offline cached T4 diagnostics mode or on Google Colab T4 (`--share`) for live custom MP4 inference during the poster & demo session.

---

## 1. Tab 1 — `🎯 Can YOU Beat the Detector?` (1:1 Twin Challenge)

```text
+------------------------------------------------------------------------------+
|  SWE 599 — Commercial AI Avatar Forensics Demo                               |
|  Compare your guess with the detector. Scores >= 0.50 indicate an avatar.    |
+------------------------------------------------------------------------------+
|  [ 🎯 Can YOU Beat the Detector? ]  [ 🔬 Live Forensic Pipeline ]            |
+--------------------------------------+---------------------------------------+
|  Mystery Clip (448x448 face crop)    |  Result Banner                        |
|  +--------------------------------+  |  ✅ You got it right!                 |
|  |   Silent face-cropped MP4      |  |  - Ground Truth: Real Human (v09_a)   |
|  |   (no YouTube text spoilers)   |  |  - 7D RF (held-out): Real (0.416)     |
|  +--------------------------------+  |  - D3 Volatility: 0.478               |
|                                      |                                       |
|  [👤 Real Human] [🤖 AI Avatar]      |  Detector Comparison Table            |
|  [🎲 Next Clip]                      |  Detector         | Score | Thr | Call|
|                                      |  -----------------+-------+-----+-----|
|  👯 Paired Twin (Same Speaker)       |  Fusion · 7D RF   | 0.416 | 0.5 | Real|
|  +--------------------------------+  |  Fusion · 2D LR   | 0.452 | 0.5 | Real|
|  |   Revealed twin clip (v07)     |  |  D3 Avatar        | 0.323 | 0.5 | Real|
|  +--------------------------------+  |  Effort FF++      | 0.294 | 0.5 | Real|
|                                      |  ReStraV          | 0.521 | 0.5 | AI  |
|                                      |  VideoMAE / SigLIP| ...   | 0.5 | Real|
|                                      |                                       |
|                                      |  32-Frame Temporal Forensics Plot     |
|                                      |  [D3 2nd-Order Accel] [ReStraV Angle] |
+--------------------------------------+---------------------------------------+
```

---

## 2. Tab 2 — `🔬 Live Forensic Pipeline` (Presets & Upload)

```text
+--------------------------------------+---------------------------------------+
|  Preset MP4 Dropdown                 |  Cached / Live Verdict Summary        |
|  [ [FAKE - HeyGen] Speaker (v01) v ] |  Cached 7D RF · Real Human (0.133)    |
|                                      |                                       |
|  Or Upload Custom MP4 (optional)     |  Model Predictions Table              |
|  +--------------------------------+  |  Detector         | Score | Thr | Call|
|  |   Drop MP4 or Click to Browse  |  |  -----------------+-------+-----+-----|
|  +--------------------------------+  |  ...                                  |
|                                      |                                       |
|  [x] Use cached T4 diagnostics       |  Temporal Trajectory Diagnostics Plot |
|  [ 🔍 Analyze Video ]                |  [D3 2nd-Order Accel] [ReStraV Angle] |
|                                      |                                       |
|  Face Preview Strip (4 Frames)       |  Forensic JSON Report                 |
|  [f1] [f2] [f3] [f4]                 |  { "clip_id": ..., "scores": {...} }  |
+--------------------------------------+---------------------------------------+
```

---

## 3. UI State Flow

```mermaid
flowchart LR
    Start["Select Tab"] --> T1["Tab 1: Twin Challenge"]
    Start --> T2["Tab 2: Forensic Pipeline"]

    T1 --> Guess["User guesses Real / AI Avatar"]
    Guess --> Reveal["Show Ground Truth + Held-Out Scores + Temporal Plot + Twin Clip"]

    T2 --> Mode{"Cached mode & preset?"}
    Mode -- Yes --> Lookup["Read v4_roi_results CSV/JSON + 4-frame preview strip"]
    Mode -- No --> Deps{"GPU/ML deps installed?"}
    Deps -- No --> Warn["Show friendly local-CPU warning & suggest cached mode or Colab T4"]
    Deps -- Yes --> Live["MTCNN -> D3 + ReStraV + Effort FF++ -> 7D RF Fusion"]
    Lookup --> Render["Render Verdict + Table + Temporal Plot + JSON"]
    Live --> Render
```
