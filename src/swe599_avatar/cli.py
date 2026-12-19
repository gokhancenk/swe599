"""Command-line entry point for the SWE 599 AI Avatar detection pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from swe599_avatar.evaluation import evaluate_manifest, generate_all_plots
from swe599_avatar.fusion import run_fusion_benchmark
from swe599_avatar.ingestion import ingest_manifest
from swe599_avatar.manifest import find_unpaired_speakers, load_manifest, summarize_manifest
from swe599_avatar.pipeline import DEFAULT_CLASSIFIERS, DEFAULT_EVAL_MODELS, run_full_pipeline
from swe599_avatar.preprocessing import preprocess_manifest


def cmd_manifest_stats(manifest_path: Path) -> int:
    df = load_manifest(manifest_path)
    stats = summarize_manifest(df)
    unpaired = find_unpaired_speakers(df)
    print(f"Manifest: {manifest_path}")
    print(
        f"Clips: {stats.total_clips} total "
        f"({stats.fake_clips} fake / {stats.real_clips} real)"
    )
    print(
        f"Speakers: {stats.unique_speakers} unique "
        f"({stats.paired_speakers} identity-matched pairs)"
    )
    if unpaired:
        print(f"Unpaired speakers: {', '.join(unpaired)}")
    print("Fake generators:")
    for gen, count in stats.generators.items():
        print(f"  - {gen}: {count}")
    return 0


def cmd_ingest(
    manifest_path: Path,
    data_dir: Path,
    clips: str | None,
    overwrite: bool,
    dry_run: bool,
) -> int:
    clip_ids = clips.split(",") if clips else None
    report = ingest_manifest(
        manifest_path=manifest_path,
        data_dir=data_dir,
        clip_ids=clip_ids,
        overwrite=overwrite,
        dry_run=dry_run,
    )
    prefix = "[DRY-RUN] " if dry_run else ""
    print(
        f"{prefix}Ingestion finished: downloaded={report.downloaded}, "
        f"trimmed={report.trimmed}, skipped_raw={report.skipped_raw}, "
        f"skipped_clips={report.skipped_clips}, failed={len(report.failed)}"
    )
    for err in report.failed:
        print(f"  ERROR: {err}")
    return 0 if not report.failed else 1


def cmd_preprocess(
    manifest_path: Path,
    data_dir: Path,
    clips: str | None,
    overwrite: bool,
) -> int:
    clip_ids = clips.split(",") if clips else None
    report = preprocess_manifest(
        manifest_path=manifest_path,
        data_dir=data_dir,
        clip_ids=clip_ids,
        overwrite=overwrite,
    )
    rate = report.mtcnn_hits / max(1, report.mtcnn_total)
    print(
        f"Preprocessing finished: processed={report.processed}, skipped={report.skipped}, "
        f"mtcnn_capture={report.mtcnn_hits}/{report.mtcnn_total} ({rate:.1%}), "
        f"failed={len(report.failed)}"
    )
    for err in report.failed:
        print(f"  ERROR: {err}")
    return 0 if not report.failed else 1


def cmd_evaluate(
    manifest_path: Path, data_dir: Path, models: str, output_dir: Path | None, clips: str | None
) -> int:
    summary, _ = evaluate_manifest(
        manifest_path=manifest_path,
        data_dir=data_dir,
        model_keys=[m for m in models.split(",") if m.strip()],
        output_dir=output_dir,
        clip_ids=clips.split(",") if clips else None,
    )
    print(summary.to_string(index=False))
    return 0


def cmd_fuse(args: argparse.Namespace) -> int:
    summary, _ = run_fusion_benchmark(
        manifest_path=args.manifest,
        data_dir=args.data_dir,
        features_json=args.features_json,
        output_dir=args.output_dir,
        n_splits=args.n_splits,
        classifier=args.classifier,
        include_fft=not args.no_fft,
    )
    print(summary.to_string(index=False))
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    for p in generate_all_plots(results_dir=args.results_dir, output_dir=args.output_dir):
        print(f"Saved: {p}")
    return 0


def cmd_run_all(args: argparse.Namespace) -> int:
    res = run_full_pipeline(
        manifest_path=args.manifest,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        models=[m.strip() for m in args.models.split(",") if m.strip()],
        classifiers=[c.strip() for c in args.classifiers.split(",") if c.strip()],
        n_splits=args.n_splits,
        include_fft=not args.no_fft,
        skip_ingest=args.skip_ingest,
        skip_preprocess=args.skip_preprocess,
        skip_evaluate=args.skip_evaluate,
        skip_fuse=args.skip_fuse,
        skip_plot=args.skip_plot,
    )
    print(f"Pipeline completed stages: {', '.join(res['executed'])} -> {res['output_dir']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swe599",
        description="SWE 599 Commercial AI Avatar Deepfake Detection CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_stats = sub.add_parser("manifest-stats", help="Validate manifest and print dataset stats")
    p_stats.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))

    p_ingest = sub.add_parser("ingest", help="Download YouTube sources and trim/crop MP4 clips")
    p_ingest.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    p_ingest.add_argument("--data-dir", type=Path, required=True)
    p_ingest.add_argument("--clips", type=str, default=None, help="Comma-separated clip_ids")
    p_ingest.add_argument("--overwrite", action="store_true", help="Re-download and re-trim clips")
    p_ingest.add_argument("--dry-run", action="store_true", help="Plan actions without executing")

    p_pre = sub.add_parser("preprocess", help="Run MTCNN dual-stream face cropping & NPZ cache")
    p_pre.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    p_pre.add_argument("--data-dir", type=Path, required=True)
    p_pre.add_argument("--clips", type=str, default=None, help="Comma-separated clip_ids")
    p_pre.add_argument("--overwrite", action="store_true", help="Re-extract cached NPZ crops")

    p_eval = sub.add_parser("evaluate", help="Run Legacy and 2025 SOTA detectors on cached crops")
    p_eval.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    p_eval.add_argument("--data-dir", type=Path, required=True)
    p_eval.add_argument("--models", type=str, default="sota2025", help="Keys/groups (sota2025,all)")
    p_eval.add_argument("--output-dir", type=Path, default=None)
    p_eval.add_argument("--clips", type=str, default=None, help="Comma-separated clip_ids")

    p_fuse = sub.add_parser("fuse", help="Run speaker-disjoint GroupKFold Avatar Forensics Fusion")
    p_fuse.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    p_fuse.add_argument("--data-dir", type=Path, required=True)
    p_fuse.add_argument("--features-json", type=Path, default=None)
    p_fuse.add_argument("--output-dir", type=Path, default=None)
    p_fuse.add_argument("--n-splits", type=int, default=5)
    p_fuse.add_argument("--classifier", type=str, default="logreg", choices=("logreg", "mlp", "rf"))
    p_fuse.add_argument("--no-fft", action="store_true", help="Skip optional NPZ FFT cues")

    p_plot = sub.add_parser("plot", help="Generate 4 core 300 DPI figures from outputs")
    p_plot.add_argument("--results-dir", type=Path, required=True)
    p_plot.add_argument("--output-dir", type=Path, default=None)

    p_all = sub.add_parser("run-all", help="Run idempotent end-to-end benchmark & plotting")
    p_all.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    p_all.add_argument("--data-dir", type=Path, required=True)
    p_all.add_argument("--output-dir", type=Path, default=None)
    p_all.add_argument("--models", type=str, default=",".join(DEFAULT_EVAL_MODELS) + ",legacy")
    p_all.add_argument("--classifiers", type=str, default=",".join(DEFAULT_CLASSIFIERS))
    p_all.add_argument("--n-splits", type=int, default=5)
    p_all.add_argument("--no-fft", action="store_true")
    p_all.add_argument("--skip-ingest", action="store_true")
    p_all.add_argument("--skip-preprocess", action="store_true")
    p_all.add_argument("--skip-evaluate", action="store_true")
    p_all.add_argument("--skip-fuse", action="store_true")
    p_all.add_argument("--skip-plot", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "manifest-stats":
        return cmd_manifest_stats(args.manifest)
    if args.command == "ingest":
        return cmd_ingest(
            manifest_path=args.manifest,
            data_dir=args.data_dir,
            clips=args.clips,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
    if args.command == "preprocess":
        return cmd_preprocess(
            manifest_path=args.manifest,
            data_dir=args.data_dir,
            clips=args.clips,
            overwrite=args.overwrite,
        )
    if args.command == "evaluate":
        return cmd_evaluate(args.manifest, args.data_dir, args.models, args.output_dir, args.clips)
    if args.command == "fuse":
        return cmd_fuse(args)
    if args.command == "plot":
        return cmd_plot(args)
    if args.command == "run-all":
        return cmd_run_all(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
