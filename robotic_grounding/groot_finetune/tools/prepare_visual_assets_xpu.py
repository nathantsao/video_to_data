"""Prepare the released visual assets for offline Filament replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from robotic_grounding.tasks.scene_utils.visual_dr_xpu import DOME_TEXTURES, MATERIAL_POOLS


ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com"


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _download(path: Path, destination: Path) -> str:
    url = f"{ASSET_ROOT}/{path.as_posix()}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=60) as response, destination.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    return url


def prepare_assets(output: Path, cmgen: str) -> None:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"visual asset output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="visual-assets-", dir=output.parent) as temp:
        work = Path(temp)
        staged = work / "assets"
        manifest = {}
        for path in map(Path, DOME_TEXTURES):
            source = work / "source.hdr"
            url = _download(path, source)
            with TemporaryDirectory(prefix="cmgen", dir=work) as deploy:
                subprocess.run([cmgen, "--quiet", "--format=ktx", "--size=256", f"--deploy={deploy}", str(source)],
                               check=True, timeout=120)
                cubemap, = Path(deploy).glob("*_ibl.ktx")
                relative = path.parent / f"{path.stem}_ibl.ktx"
                destination = staged / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(cubemap, destination)
            manifest[relative.as_posix()] = {"url": url, "source_sha256": _sha256(source),
                                            "sha256": _sha256(destination)}
        for path in sorted({Path(path) for paths, _ in MATERIAL_POOLS.values() for path in paths}):
            destination = staged / path
            url = _download(path, destination)
            manifest[path.as_posix()] = {"url": url, "sha256": _sha256(destination)}
        (staged / "asset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        staged.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cmgen", default="cmgen", help="Filament cmgen executable")
    args = parser.parse_args()
    prepare_assets(args.output, args.cmgen)


if __name__ == "__main__":
    main()