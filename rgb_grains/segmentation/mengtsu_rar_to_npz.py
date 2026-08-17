#!/usr/bin/env python3
"""Convert the Mengtsu et al. (Turkish OMU bread-wheat) grain-image archive
to the project's standard per-grain ``.npz`` format, so it can be consumed
by ``rgb_grains.data.dataset.load_datasets_microplot_split`` via
``--dataset-choice mengtsu``.

Source layout (after extracting the vendored ``Turkish_dataset.tar.gz``):

    Turkish_dataset/<Variety>.rar
      <Variety>/<grain_id: 01..NN>/IMG_xxxxx_output.jpg   (RGB JPEG, ~250x250)

One ``.rar`` per variety (127 varieties in the archive this was built
against), each with ~50 physically distinct grains photographed from
multiple angles/exposures (~75 images/grain). There is no metadata file:
the variety and grain identity come from the folder path, not the filename.

Output layout:

    <out-dir>/mengtsu<variety_idx:03d>_g<grain_id>_v<view_idx:02d>_<stem>.npz
      key "x": (252, 252, 3) int16 array (bilinear-resized to match the
      252x252 shape the rest of the pipeline's ``load_bunch`` expects)

    <varieties-csv>: variety_idx -> variety_name, consumed by
    ``rgb_grains.data.dataset._load_mengtsu_varieties()``.

Views are subsampled per grain (``--views-per-grain``, default 10) with a
fixed seed, both to keep the on-disk/in-RAM footprint tractable (the
existing pipeline loads a whole split into one array in memory) and because
the 75 raw photos of a single grain are heavily correlated. At the default
of 10, the converted dataset is ~63.5k images (127 varieties x 50 grains x
10 views) which the pipeline's default (non-debug) loading loads fully into
RAM as int16 (~24 GB). Raise --views-per-grain for a larger-memory machine
doing a full-scale run; a ``--debugMode``/smoke run truncates well before
that regardless (see the ``limit_per_year`` handling in dataset.py).

Extraction of the vendored ``.rar`` archives shells out to ``bsdtar``
(bundled with macOS and most Linux distros via libarchive), avoiding a new
Python dependency for a one-off conversion tool.
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

IMG_SIZE = 252


def _extract_rar(rar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["bsdtar", "-xf", str(rar_path), "-C", str(dest_dir)], check=True)


def _find_variety_dir(extract_dest: Path, variety_name: str) -> Path:
    """The rar extracts to extract_dest/<variety_name>/<grain>/*.jpg. Some
    archive member names may not byte-for-byte match the .rar filename stem
    (accented characters, Unicode normalization), so fall back to "the one
    directory that got extracted" if the exact name isn't found."""
    exact = extract_dest / variety_name
    if exact.is_dir():
        return exact
    candidates = [p for p in extract_dest.iterdir() if p.is_dir()]
    assert len(candidates) == 1, (
        f"Unexpected extraction layout for {variety_name!r}: "
        f"expected exactly one top-level directory, got {[p.name for p in candidates]}"
    )
    return candidates[0]


def _iter_grain_images(variety_dir: Path):
    """Yield (grain_id, [image_paths]) for every grain subfolder, sorted."""
    for grain_dir in sorted(p for p in variety_dir.iterdir() if p.is_dir()):
        images = sorted(grain_dir.glob("*.jpg"))
        if images:
            yield grain_dir.name, images


def convert(
    archive_dir: Path,
    out_dir: Path,
    varieties_csv: Path,
    views_per_grain: int = 10,
    seed: int = 42,
):
    rar_files = sorted(archive_dir.glob("*.rar"))
    if not rar_files:
        raise SystemExit(f"No .rar files found in {archive_dir}")
    variety_names = sorted(p.stem for p in rar_files)

    out_dir.mkdir(parents=True, exist_ok=True)
    varieties_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(varieties_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variety_idx", "variety_name"])
        for idx, name in enumerate(variety_names):
            w.writerow([idx, name])
    print(f"[*] {len(variety_names)} varieties found, index written to {varieties_csv}")

    rng = random.Random(seed)
    total_images = 0
    total_grains = 0

    with tempfile.TemporaryDirectory(prefix="mengtsu_extract_") as tmp:
        tmp_path = Path(tmp)
        for variety_idx, name in enumerate(tqdm(variety_names, desc="Varieties")):
            rar_path = archive_dir / f"{name}.rar"
            extract_dest = tmp_path / f"v{variety_idx:03d}"
            _extract_rar(rar_path, extract_dest)
            variety_dir = _find_variety_dir(extract_dest, name)

            for grain_id, images in _iter_grain_images(variety_dir):
                total_grains += 1
                chosen = images if len(images) <= views_per_grain else rng.sample(images, views_per_grain)
                for view_idx, img_path in enumerate(sorted(chosen)):
                    im = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
                    x = np.asarray(im, dtype=np.int16)
                    out_name = f"mengtsu{variety_idx:03d}_g{grain_id}_v{view_idx:02d}_{img_path.stem}.npz"
                    np.savez(out_dir / out_name, x=x)
                    total_images += 1
            shutil.rmtree(extract_dest, ignore_errors=True)

    print(
        f"[*] Done: {len(variety_names)} varieties, {total_grains} grains, "
        f"{total_images} images written to {out_dir}"
    )


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--archive-dir", required=True,
        help="Path to the extracted Turkish_dataset/ directory (containing *.rar files)",
    )
    p.add_argument(
        "--out-dir", required=True,
        help="Output directory for the converted .npz files (e.g. data/mengtsu_processed)",
    )
    p.add_argument(
        "--varieties-csv", default=None,
        help="Where to write the variety-index CSV (default: rgb_grains/data/mengtsu_varieties.csv)",
    )
    p.add_argument(
        "--views-per-grain", type=int, default=10,
        help="Max number of images kept per physical grain (default: 10). Raise this for a "
             "full-scale run on a bigger machine (up to 75, the number of raw photos per grain).",
    )
    p.add_argument("--seed", type=int, default=42, help="Seed for per-grain view subsampling (default: 42)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    varieties_csv = (
        Path(args.varieties_csv)
        if args.varieties_csv
        else Path(__file__).resolve().parent.parent / "data" / "mengtsu_varieties.csv"
    )
    convert(
        archive_dir=Path(args.archive_dir),
        out_dir=Path(args.out_dir),
        varieties_csv=varieties_csv,
        views_per_grain=args.views_per_grain,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
