#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROGRAM_ROOT = SCRIPT_DIR.parent
if str(PROGRAM_ROOT) not in sys.path:
    sys.path.insert(0, str(PROGRAM_ROOT))

from 公共.project_paths import LEGACY_PROGRAM_ROOT, NEW_RESULTS_ROOT, REAL_DATASET_ROOT, ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mainline wrapper for preparing real background slices in the new instance-sizing workspace."
    )
    parser.add_argument("--dataset-root", type=Path, default=REAL_DATASET_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=NEW_RESULTS_ROOT / "background_slices_mainline_v1",
    )
    parser.add_argument("--slice-size", type=int, default=1024)
    parser.add_argument("--overlap-step", type=int, default=512)
    parser.add_argument("--min-particle-count", type=int, default=8)
    parser.add_argument(
        "--max-particle-count",
        type=int,
        default=0,
        help="Optional upper bound for the particle-count proxy. Use this to keep background slices label-clean.",
    )
    parser.add_argument("--max-slices-per-image", type=int, default=8)
    parser.add_argument(
        "--remove-particles",
        action="store_true",
        help="Inpaint detected particles before saving the real background slices.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    legacy_script = LEGACY_PROGRAM_ROOT / "仿真" / "prepare_real_background_slices.py"
    command = [
        sys.executable,
        str(legacy_script),
        "--dataset-root",
        str(args.dataset_root),
        "--output-dir",
        str(args.output_dir),
        "--slice-size",
        str(args.slice_size),
        "--overlap-step",
        str(args.overlap_step),
        "--min-particle-count",
        str(args.min_particle_count),
        "--max-slices-per-image",
        str(args.max_slices_per_image),
    ]
    if args.max_particle_count > 0:
        command.extend(["--max-particle-count", str(args.max_particle_count)])
    if args.remove_particles:
        command.append("--remove-particles")
    print("[mainline] prepare background slices", flush=True)
    print("[mainline] cmd:", " ".join(command), flush=True)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
