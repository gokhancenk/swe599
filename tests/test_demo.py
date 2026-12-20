"""CPU unit tests for the 2-Tab Gradio demo helpers and 1:1 twin pair configuration."""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
PAIRS_JSON = REPO_ROOT / "app" / "demo_pairs.json"
MANIFEST_CSV = REPO_ROOT / "data" / "manifest.csv"


def _load_demo_module():
    spec = importlib.util.spec_from_file_location("swe599_demo", REPO_ROOT / "app" / "demo.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_demo_pairs_are_strict_1to1_twins():
    pairs = json.loads(PAIRS_JSON.read_text(encoding="utf-8"))
    man = pd.read_csv(MANIFEST_CSV).set_index("clip_id")
    assert len(pairs) >= 10
    seen = set()
    for p in pairs:
        sid, rc, fc = p["speaker_id"], p["real_clip"], p["fake_clip"]
        assert sid not in seen
        seen.add(sid)
        assert man.loc[rc, "label"] == "real" and man.loc[rc, "speaker_id"] == sid
        assert man.loc[fc, "label"] == "fake" and man.loc[fc, "speaker_id"] == sid


def test_demo_bank_challenge_and_plot(tmp_path: Path):
    mod = _load_demo_module()
    pairs_file, res_dir = tmp_path / "pairs.json", tmp_path / "res"
    res_dir.mkdir()
    pairs_file.write_text(
        json.dumps([{"speaker_id": "S01", "speaker_name": "Alice",
                     "real_clip": "r1", "fake_clip": "f1"}]), encoding="utf-8"
    )
    pd.DataFrame([
        {"clip_id": "r1", "label": "real", "generator": "Authentic",
         "D3_Avatar_ICCV25_Prob": 0.25, "Effort_FFPP_ICML25_Prob": 0.20},
        {"clip_id": "f1", "label": "fake", "generator": "HeyGen Avatar VI",
         "D3_Avatar_ICCV25_Prob": 0.78, "Effort_FFPP_ICML25_Prob": 0.65},
    ]).to_csv(res_dir / "clip_level_results.csv", index=False)
    (res_dir / "temporal_features.json").write_text(json.dumps({
        "D3_Avatar_ICCV25": {
            "r1": {"volatility": 0.35, "second_order_series": [0.1, -0.1]},
            "f1": {"volatility": 0.85, "second_order_series": [0.5, -0.6]},
        },
        "ReStraV_NeurIPS25": {
            "r1": {"mean_curvature_deg": 90.0, "turning_angles_deg": [89.0, 91.0]},
            "f1": {"mean_curvature_deg": 94.0, "turning_angles_deg": [93.0, 95.0]},
        },
    }), encoding="utf-8")
    bank = mod.load_demo_bank(pairs_json=pairs_file, results_dir=res_dir, data_dir=tmp_path)
    assert set(bank.keys()) == {"r1", "f1"}
    md, tbl, fig, _, twin_lbl = mod.evaluate_challenge_guess("f1", "fake", bank)
    assert "You got it right" in md and "HeyGen Avatar VI" in md
    assert len(tbl) == 2 and "r1" in twin_lbl and fig is not None


def test_missing_fusion_and_consistent_threshold():
    mod = _load_demo_module()
    assert "Unavailable" in mod.fusion_verdict({})
    for score in (0.49, 0.5, 0.7):
        scores = {mod.RF_KEY: score}
        table = mod.build_detector_table(scores)
        assert table.iloc[0].Call in mod.fusion_verdict(scores)


def test_live_fusion_training_excludes_preset_fold(tmp_path):
    from swe599_avatar.fusion.pipeline import D3_SCALAR_KEYS

    mod = _load_demo_module()
    rows = pd.DataFrame({
        "clip_id": ["a", "b", "c", "d"], "speaker_id": ["s1", "s1", "s2", "s2"],
        "label": ["real", "fake", "real", "fake"], "fold": [0, 0, 1, 1],
        "Effort_FFPP_ICML25_Raw": [0.8, 0.1, 0.2, 0.9],
    })
    rows.to_csv(tmp_path / "fusion_oof_predictions.csv", index=False)
    diag = {k: dict.fromkeys(D3_SCALAR_KEYS, i) for i, k in enumerate(rows.clip_id)}
    (tmp_path / "temporal_features.json").write_text(json.dumps({"D3_ICCV25": diag}))
    rows.to_csv(tmp_path / "clip_level_results.csv", index=False)
    score = mod.predict_fusion(tmp_path, diag["c"], 0.2, "a")
    rows.loc[:1, "label"] = ["fake", "real"]
    rows.to_csv(tmp_path / "clip_level_results.csv", index=False)
    assert mod.predict_fusion(tmp_path, diag["c"], 0.2, "a") == score


def test_speaker_picker_and_no_repeat_cycle(tmp_path: Path):
    mod = _load_demo_module()
    pairs = [("r1", "f1"), ("r2", "f2"), ("r3", "f3")]
    bank = {}
    for idx, (rc, fc) in enumerate(pairs, 1):
        for cid, twin, lbl in ((rc, fc, "real"), (fc, rc, "fake")):
            vp = tmp_path / f"{cid}.mp4"
            vp.write_bytes(b"mp4")
            bank[cid] = mod.DemoClip(cid, f"S{idx}", f"Spk {idx}", lbl, "Gen", twin, vp, {}, {}, {})

    cid, seen, vid, msg, *_ = mod.pick_speaker_clip(1, pairs, bank, [])
    assert cid in ("r2", "f2") and seen == [1] and vid and "Speaker 2" in msg

    visited_pairs = {1}
    for _ in range(2):
        cid, seen, *_ = mod.pick_next_unseen_speaker(pairs, bank, seen)
        pair_idx = next(i for i, p in enumerate(pairs) if cid in p)
        visited_pairs.add(pair_idx)
    assert visited_pairs == {0, 1, 2}
