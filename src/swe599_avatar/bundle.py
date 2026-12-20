"""Package only manifest-listed clips and restore them into a separate Colab workspace."""

import argparse
import shutil
from pathlib import Path
from zipfile import ZipFile

from swe599_avatar.ingestion.pipeline import clip_is_current, trim_key
from swe599_avatar.manifest import load_manifest


def bundle(manifest: Path, root: Path, archive: Path, pack=False):
    rows = {f"clips/{r.label}/{r.clip_id}.mp4": r for r in load_manifest(manifest).itertuples()}
    names = list(rows)
    if any(".." in Path(name).parts or len(Path(name).parts) != 3 for name in names):
        raise ValueError("Invalid clip path")
    if pack:
        for name, row in rows.items():
            if not clip_is_current(root / name, row):
                raise ValueError(f"Run ingest for missing or stale clip {name}")
        with ZipFile(archive, "x") as z:
            z.write(manifest, "manifest.csv")
            for name in names:
                z.write(root / name, name)
        return

    with ZipFile(archive) as z:
        if z.read("manifest.csv").splitlines() != manifest.read_bytes().splitlines():
            raise ValueError("Clip archive does not match this manifest")
        if sorted(z.namelist()) != sorted(["manifest.csv", *names]):
            raise ValueError("Missing, duplicate or unexpected archive members")
        for name in names:
            dest = root / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            tmp = dest.with_suffix(".tmp.mp4")
            with z.open(name) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
            tmp.replace(dest)
            dest.with_suffix(".trim").write_text(trim_key(rows[name]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    bundle(args.manifest, args.data_dir, args.archive, args.pack)
