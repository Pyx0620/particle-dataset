#!/usr/bin/env python3
"""Render one label-locked synthetic image and package direct figure inputs.

The output directory follows the dataset layout consumed by
``build_illustrative_main_figures.py``.  It additionally contains compact
image-level and instance-level CSV tables plus ``figure_input_manifest.json``
so a plotting script can locate every input without reconstructing paths.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROGRAM_ROOT = SCRIPT_DIR.parent
if str(PROGRAM_ROOT) not in sys.path:
    sys.path.insert(0, str(PROGRAM_ROOT))

from 公共.project_paths import NEW_RESULTS_ROOT, REAL_DATASET_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render one image from one sample series and export images, labels, "
            "and tables for Fig. 1-4 plotting."
        )
    )
    parser.add_argument("--sample-id", default="1#", help="Real sample series used for statistics and background selection.")
    parser.add_argument("--seed", type=int, default=29, help="Fixed seed for a reproducible single image.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=NEW_RESULTS_ROOT / "single_series_figure_input",
        help="Dataset-style destination; it can be passed directly to the figure builder.",
    )
    parser.add_argument("--dataset-root", type=Path, default=REAL_DATASET_ROOT)
    parser.add_argument(
        "--background-dir",
        type=Path,
        # This is the verified cleaned-slice library used by the current smoke dataset.
        default=NEW_RESULTS_ROOT / "formal_mainline_v1" / "background_slices_cleaned_single",
    )
    parser.add_argument(
        "--stats-file",
        type=Path,
        default=NEW_RESULTS_ROOT / "formal_mainline_v1" / "real_particle_stats.json",
    )
    parser.add_argument("--max-overlap-fraction", type=float, default=0.38)
    parser.add_argument("--placement-attempts", type=int, default=45)
    parser.add_argument("--export-steps", action="store_true", help="Also save the ten renderer-stage audit panels.")
    parser.add_argument("--rebuild-backgrounds", action="store_true")
    parser.add_argument(
        "--skip-render",
        action="store_true",
        help="Only build or refresh the CSV/JSON table package from an existing one-image dataset.",
    )
    return parser.parse_args()


def run(command: list[str]) -> None:
    print("[single-series-sim] cmd:", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def read_map(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    return image


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def package_figure_inputs(output_dir: Path) -> str:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No renderer manifest found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest.get("items", [])
    if len(items) != 1:
        raise RuntimeError(f"Expected exactly one rendered image, found {len(items)} in {manifest_path}")
    item = items[0]
    image_id = str(item["id"])

    true_mask = read_map(Path(item["true_mask"]))
    overlap_map = read_map(Path(item["overlap_map"]))
    defocus_map = read_map(Path(item["defocus_map"]))
    instance_map = read_map(Path(item["instance_index_map"]))
    height, width = true_mask.shape[:2]
    foreground = true_mask > 0
    overlap_pixels = overlap_map > 1
    instance_rows = list(item.get("instance_records", []))
    for row in instance_rows:
        row["image_id"] = image_id

    image_row = {
        "image_id": image_id,
        "sample_id": item["sample_id"],
        "image_width_px": width,
        "image_height_px": height,
        "background_source": item["background_source"],
        "background_mode": item["background_mode"],
        "particle_count_requested": item["particle_count_requested"],
        "particle_count_used": item["particle_count_used"],
        "visible_instance_count": item["visible_instance_count"],
        "occupancy_fraction": float(np.mean(foreground)),
        "overlap_pixel_fraction": float(np.mean(overlap_pixels)),
        "overlap_within_occupancy_fraction": float(np.mean(overlap_pixels[foreground])) if np.any(foreground) else 0.0,
        "mean_overlap_count_in_occupancy": float(np.mean(overlap_map[foreground])) if np.any(foreground) else 0.0,
        "mean_defocus_normalized_in_occupancy": float(np.mean(defocus_map[foreground])) / float(np.iinfo(defocus_map.dtype).max) if np.any(foreground) else 0.0,
        "clear_defocus_mean_abs_diff": item["clear_defocus_mean_abs_diff"],
        "clear_defocus_foreground_mean_abs_diff": item["clear_defocus_foreground_mean_abs_diff"],
    }
    write_csv(output_dir / "image_summary.csv", [image_row])
    write_csv(output_dir / "instance_summary.csv", instance_rows)

    # Relative paths let the bundle be moved without breaking downstream readers.
    channels = {
        "defocused_image": item["defocused_image"],
        "near_focus_image": item["clear_image"],
        "occupancy_mask": item["true_mask"],
        "apparent_defocus_map": item["defocus_map"],
        "apparent_defocus_visualization": item["defocus_map_visualization"],
        "overlap_map": item["overlap_map"],
        "overlap_visualization": item["overlap_visualization"],
        "instance_index_map": item["instance_index_map"],
        "instance_visualization": item["instance_index_visualization"],
        "center_map": item["center_map"],
    }
    figure_manifest = {
        "image_id": image_id,
        "sample_id": item["sample_id"],
        "dataset_dir": str(output_dir.resolve()),
        "channels": {name: str(Path(path).resolve().relative_to(output_dir.resolve())) for name, path in channels.items()},
        "tables": {
            "image_summary": "image_summary.csv",
            "instance_summary": "instance_summary.csv",
            "renderer_particles": "particles.csv",
            "renderer_manifest": "manifest.json",
        },
        "renderer_steps": {
            name: str(Path(path).resolve().relative_to(output_dir.resolve()))
            for name, path in item.get("simulation_step_outputs", {}).items()
        },
        "usage": {
            "figure_builder": (
                f'python "{PROGRAM_ROOT / "绘图" / "build_illustrative_main_figures.py"}" '
                f'--dataset-dir "{output_dir.resolve()}" --image-id "{image_id}" '
                f'--config "{PROGRAM_ROOT / "绘图" / "illustrative_figure_config.json"}" '
                f'--output-dir "{output_dir.resolve() / "figure_layouts"}"'
            ),
            "note": "Images and labels are simulation ground truth. Configured prediction panels remain illustrative, not model inference.",
        },
    }
    (output_dir / "figure_input_manifest.json").write_text(
        json.dumps(figure_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return image_id


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if not args.skip_render:
        command = [
            sys.executable,
            str(SCRIPT_DIR / "run_clean_background_simulation.py"),
            "--dataset-root", str(args.dataset_root),
            "--background-dir", str(args.background_dir),
            "--stats-file", str(args.stats_file),
            "--output-dir", str(output_dir),
            "--count", "1",
            "--sample-mode", "single",
            "--sample-id", args.sample_id,
            "--seed", str(args.seed),
            "--max-overlap-fraction", str(args.max_overlap_fraction),
            "--placement-attempts", str(args.placement_attempts),
        ]
        if args.export_steps:
            command.append("--export-steps")
        if args.rebuild_backgrounds:
            command.append("--rebuild-backgrounds")
        run(command)
    image_id = package_figure_inputs(output_dir)
    print(f"[single-series-sim] figure-ready image: {image_id}", flush=True)
    print(f"[single-series-sim] package manifest: {output_dir / 'figure_input_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
