"""Command-line entry point for the SWE 599 AI Avatar detection pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from swe599_avatar.manifest import find_unpaired_speakers, load_manifest, summarize_manifest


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swe599",
        description="SWE 599 Commercial AI Avatar Deepfake Detection CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_stats = sub.add_parser("manifest-stats", help="Validate manifest and print dataset stats")
    p_stats.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "manifest-stats":
        return cmd_manifest_stats(args.manifest)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
