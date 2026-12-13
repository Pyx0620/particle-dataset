#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROGRAM_ROOT = SCRIPT_DIR.parent
if str(PROGRAM_ROOT) not in sys.path:
    sys.path.insert(0, str(PROGRAM_ROOT))

from 公共.instance_ops import (
    build_center_heatmap,
    extract_instance_records,
    save_instance_index_map,
    save_instance_index_visualization,
    save_overlap_visualization,
)
from 公共.project_paths import LEGACY_PROGRAM_ROOT, NEW_RESULTS_ROOT, REAL_DATASET_ROOT, ensure_dir

LEGACY_SIM_ROOT = LEGACY_PROGRAM_ROOT / "仿真"
if str(LEGACY_SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_SIM_ROOT))

import procedural_optical_sim as legacy_proc  # type: ignore
from from_scratch_defocus_sim import (  # type: ignore
    apply_disk_psf,
    build_optical_support,
    equivalent_diameter,
    group_images_by_sample,
    load_real_stats,
    save_u16,
    save_u8,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the isolated instance-aware synthetic dataset for the new mainline."
    )
    parser.add_argument("--dataset-root", type=Path, default=REAL_DATASET_ROOT)
    parser.add_argument(
        "--background-slices-root",
        type=Path,
        default=NEW_RESULTS_ROOT / "background_slices_mainline_v1",
    )
    parser.add_argument(
        "--stats-file",
        type=Path,
        default=NEW_RESULTS_ROOT / "real_particle_stats_mainline_v1.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=NEW_RESULTS_ROOT / "defocus_dataset_instance_mainline_v1",
    )
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--sample-mode", choices=("single", "mixed"), default="single")
    parser.add_argument("--sample-id", type=str, default="")
    parser.add_argument("--max-overlap-fraction", type=float, default=0.38)
    parser.add_argument("--placement-attempts", type=int, default=45)
    parser.add_argument("--stats-blend-weight", type=float, default=0.35)
    parser.add_argument("--defocus-threshold", type=float, default=1.2)
    parser.add_argument("--defocus-range", type=float, nargs=2, default=(0.0, 10.0), metavar=("MIN", "MAX"))
    parser.add_argument("--depth-range", type=float, nargs=2, default=(-1.35, 1.35), metavar=("MIN", "MAX"))
    parser.add_argument("--depth-falloff", type=float, default=1.25)
    parser.add_argument("--defocus-floor", type=float, default=0.18)
    parser.add_argument("--noise-std", type=float, default=1.2)
    parser.add_argument("--final-blur-sigma", type=float, default=0.45)
    parser.add_argument(
        "--background-close-kernel",
        type=int,
        default=31,
        help="Morphological closing kernel used to suppress unlabeled particles in real background slices.",
    )
    parser.add_argument(
        "--background-smooth-sigma",
        type=float,
        default=9.0,
        help="Gaussian smoothing sigma used after background closing.",
    )
    parser.add_argument(
        "--background-detail",
        type=float,
        default=0.10,
        help="Residual real-background detail strength after cleaning. Lower values reduce unlabeled particle texture.",
    )
    parser.add_argument(
        "--background-tone-mode",
        choices=("fixed", "source"),
        default="fixed",
        help="Use fixed dataset-wide statistics or preserve each source slice's mean and contrast.",
    )
    parser.add_argument(
        "--background-camera-texture",
        choices=("synthetic", "low_frequency", "none"),
        default="synthetic",
        help="Add full synthetic texture, weak low-frequency fog only, or no post-cleaning texture.",
    )
    parser.add_argument("--background-target-mean", type=float, default=154.0)
    parser.add_argument("--background-target-std", type=float, default=18.0)
    parser.add_argument(
        "--export-steps",
        action="store_true",
        help=(
            "Export intermediate images for each rendered sample under "
            "simulation_steps/<image_id>/ without changing the simulation."
        ),
    )
    return parser.parse_args()


def write_particles_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_clear_support(binary: np.ndarray) -> np.ndarray:
    return binary.astype(np.float32)


def finalize_clear_image_mainline(gray: np.ndarray) -> np.ndarray:
    return np.clip(gray, 0.0, 255.0).astype(np.uint8)


def finalize_defocused_image_mainline(
    gray: np.ndarray,
    args: argparse.Namespace,
    rng: legacy_proc.random.Random,
) -> np.ndarray:
    clipped = np.clip(gray, 0.0, 255.0).astype(np.float32)
    if float(args.camera_poisson_scale) > 0:
        poisson = np.random.default_rng(rng.randint(0, 2**31 - 1)).poisson(np.clip(clipped, 0.0, None)).astype(np.float32)
        clipped += (poisson - clipped) * float(args.camera_poisson_scale)
    residual = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 1.0, (48, 48)).astype(np.float32)
    residual = cv2.resize(residual, (clipped.shape[1], clipped.shape[0]), interpolation=cv2.INTER_CUBIC)
    residual = cv2.GaussianBlur(residual, (0, 0), rng.uniform(5.0, 10.0))
    clipped += residual * rng.uniform(0.4, 1.1)
    blur_sigma = max(float(args.final_blur_sigma), 0.45)
    if rng.random() < float(args.camera_post_blur_prob):
        blur_sigma += rng.uniform(
            float(args.camera_post_blur_sigma_range[0]),
            float(args.camera_post_blur_sigma_range[1]),
        )
    clipped = cv2.GaussianBlur(clipped, (0, 0), blur_sigma)
    if float(args.noise_std) > 0:
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(
            0.0,
            float(args.noise_std),
            size=clipped.shape,
        ).astype(np.float32)
        clipped += noise
    return np.clip(clipped, 0.0, 255.0).astype(np.uint8)


def scalar_to_u8_visualization(array: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    arr = np.clip(array.astype(np.float32), 0.0, None)
    max_value = float(arr.max())
    if max_value <= 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    normalized = np.power(arr / max_value, gamma)
    return np.clip(normalized * 255.0, 0.0, 255.0).astype(np.uint8)


def export_simulation_steps(
    step_dir: Path,
    *,
    background: np.ndarray,
    clear_canvas: np.ndarray,
    defocus_canvas: np.ndarray,
    defocused_image: np.ndarray,
    true_mask: np.ndarray,
    defocus_support_mask: np.ndarray,
    defocus_map_visualization: np.ndarray,
    overlap_map: np.ndarray,
    instance_index_map: np.ndarray,
    center_map: np.ndarray,
) -> dict[str, str]:
    """Save the aggregate state after each simulation stage for visual auditing."""
    ensure_dir(step_dir)
    paths = {
        "01_selected_background": step_dir / "01_selected_background.png",
        "02_near_focus_composite": step_dir / "02_near_focus_composite.png",
        "03_defocus_composite_pre_camera": step_dir / "03_defocus_composite_pre_camera.png",
        "04_final_defocused_image": step_dir / "04_final_defocused_image.png",
        "05_true_occupancy": step_dir / "05_true_occupancy.png",
        "06_defocus_optical_support": step_dir / "06_defocus_optical_support.png",
        "07_apparent_defocus_map": step_dir / "07_apparent_defocus_map.png",
        "08_overlap_map": step_dir / "08_overlap_map.png",
        "09_instance_index": step_dir / "09_instance_index.png",
        "10_center_supervision": step_dir / "10_center_supervision.png",
    }
    save_u8(paths["01_selected_background"], np.clip(background, 0.0, 255.0).astype(np.uint8))
    save_u8(paths["02_near_focus_composite"], np.clip(clear_canvas, 0.0, 255.0).astype(np.uint8))
    save_u8(paths["03_defocus_composite_pre_camera"], np.clip(defocus_canvas, 0.0, 255.0).astype(np.uint8))
    save_u8(paths["04_final_defocused_image"], defocused_image)
    save_u8(paths["05_true_occupancy"], true_mask)
    save_u8(paths["06_defocus_optical_support"], defocus_support_mask)
    save_u8(paths["07_apparent_defocus_map"], defocus_map_visualization)
    save_overlap_visualization(paths["08_overlap_map"], overlap_map)
    save_instance_index_visualization(paths["09_instance_index"], instance_index_map)
    save_u8(paths["10_center_supervision"], np.round(center_map * 255.0).astype(np.uint8))
    return {name: str(path) for name, path in paths.items()}


def build_legacy_render_args(args: argparse.Namespace) -> argparse.Namespace:
    saved_argv = sys.argv[:]
    try:
        sys.argv = [
            saved_argv[0] if saved_argv else "render_instance_dataset_mainline.py",
            "--stats-file",
            str(args.stats_file),
            "--output-dir",
            str(args.output_dir),
        ]
        return legacy_proc.parse_args()
    finally:
        sys.argv = saved_argv


def main() -> None:
    args = parse_args()
    if not args.stats_file.exists():
        stats_script = LEGACY_SIM_ROOT / "from_scratch_defocus_sim.py"
        command = [
            sys.executable,
            str(stats_script),
            "analyze-real-stats",
            "--dataset-root",
            str(args.dataset_root),
            "--output-path",
            str(args.stats_file),
            "--seed",
            "23",
            "--max-images-per-sample",
            "200",
            "--num-workers",
            "6",
        ]
        print("[instance-mainline] analyze real stats first", flush=True)
        print("[instance-mainline] cmd:", " ".join(command), flush=True)
        subprocess.run(command, check=True)
    real_stats = load_real_stats(args.stats_file)
    raw_groups = group_images_by_sample(args.dataset_root)
    slice_groups = legacy_proc.load_background_slice_groups(args.background_slices_root)
    if not raw_groups:
        raise SystemExit(f"No source images found under {args.dataset_root}")

    sample_ids = sorted(real_stats.get("samples", {}).keys()) if real_stats else sorted(raw_groups.keys())
    if args.sample_id:
        if args.sample_id not in sample_ids:
            raise SystemExit(f"Sample {args.sample_id} not found in stats")
        sample_ids = [args.sample_id]

    render_args = build_legacy_render_args(args)
    render_args.dataset_root = args.dataset_root
    render_args.background_slices_root = args.background_slices_root
    render_args.stats_file = args.stats_file
    render_args.output_dir = args.output_dir
    render_args.seed = args.seed
    render_args.count = args.count
    render_args.sample_mode = args.sample_mode
    render_args.sample_id = args.sample_id
    render_args.max_overlap_fraction = args.max_overlap_fraction
    render_args.placement_attempts = args.placement_attempts
    render_args.stats_blend_weight = args.stats_blend_weight
    render_args.defocus_threshold = args.defocus_threshold
    render_args.defocus_range = tuple(args.defocus_range)
    render_args.depth_range = tuple(args.depth_range)
    render_args.depth_falloff = args.depth_falloff
    render_args.defocus_floor = args.defocus_floor
    render_args.noise_std = args.noise_std
    render_args.final_blur_sigma = args.final_blur_sigma
    render_args.background_close_kernel = args.background_close_kernel
    render_args.background_smooth_sigma = args.background_smooth_sigma
    render_args.background_detail = args.background_detail
    render_args.background_tone_mode = args.background_tone_mode
    render_args.background_camera_texture = args.background_camera_texture
    render_args.background_target_mean = args.background_target_mean
    render_args.background_target_std = args.background_target_std

    rng = np.random.default_rng(args.seed)
    py_rng = legacy_proc.random.Random(args.seed)
    canvas_w, canvas_h = int(render_args.canvas_size[0]), int(render_args.canvas_size[1])
    canvas_area = float(canvas_w * canvas_h)
    out = args.output_dir.resolve()
    for name in (
        "defocused_images",
        "clear_images",
        "true_masks",
        "defocus_maps",
        "defocus_map_visualizations",
        "defocus_masks",
        "defocus_support_masks",
        "overlap_maps",
        "overlap_visualizations",
        "instance_index_maps",
        "instance_index_visualizations",
        "center_maps",
        "instance_annotations",
    ):
        ensure_dir(out / name)

    manifest: list[dict] = []
    particle_rows: list[dict] = []

    for index in range(args.count):
        sample_id = sample_ids[index % len(sample_ids)] if args.sample_mode == "single" else py_rng.choice(sample_ids)
        sample_stats = (real_stats or {}).get("samples", {}).get(sample_id)
        background, background_source, background_foreground_fraction, background_mode = legacy_proc.choose_background_canvas(
            sample_id,
            slice_groups,
            raw_groups,
            canvas_w,
            canvas_h,
            render_args,
            py_rng,
        )

        clear_canvas = background.copy()
        defocus_canvas = background.copy()
        true_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        defocus_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        defocus_support_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        defocus_map = np.zeros((canvas_h, canvas_w), dtype=np.float32)
        occupancy = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        overlap_map = np.zeros((canvas_h, canvas_w), dtype=np.uint16)
        visible_score_map = np.zeros((canvas_h, canvas_w), dtype=np.float32)
        instance_index_map = np.zeros((canvas_h, canvas_w), dtype=np.uint16)
        particle_records: list[dict] = []
        instance_meta: dict[int, dict] = {}
        cluster_anchors = legacy_proc.build_cluster_anchors(canvas_w, canvas_h, py_rng, render_args)

        particle_total = legacy_proc.sample_particle_total(sample_stats, canvas_area, py_rng, render_args)
        instance_id = 1

        for _ in range(particle_total):
            group = legacy_proc.sample_particle_group(py_rng, render_args)
            target_eq = legacy_proc.sample_target_diameter(sample_stats, group, py_rng, render_args)
            target_delta = legacy_proc.sample_target_delta(sample_stats, py_rng)
            local_mask, shape_mode = legacy_proc.create_geometry_mask(target_eq, group, py_rng)
            binary = (local_mask > 0.5).astype(np.uint8)
            if binary.sum() == 0:
                continue
            h, w = binary.shape
            if h >= canvas_h or w >= canvas_w:
                continue

            overlap_prob = 0.10 + float(legacy_proc.GROUP_CONFIGS[group]["overlap_boost"])
            placement = legacy_proc.place_particle(
                binary,
                occupancy,
                cluster_anchors,
                overlap_prob,
                py_rng,
                render_args,
                canvas_w,
                canvas_h,
            )
            if placement is None:
                continue
            x, y = placement

            z, focus_group = legacy_proc.sample_axial_depth(group, py_rng, render_args)
            sigma_physics = legacy_proc.depth_to_sigma(z, target_eq, render_args)
            sigma_stats = legacy_proc.sample_stats_sigma(sample_stats, py_rng, render_args)
            sigma = sigma_physics if sigma_stats is None else (
                (1.0 - float(render_args.stats_blend_weight)) * sigma_physics
                + float(render_args.stats_blend_weight) * sigma_stats
            )

            disk_radius = max(1, int(round(0.42 * sigma + 1.0)))
            absorption, absorption_peak = legacy_proc.geometry_to_absorption(
                local_mask,
                group,
                disk_radius,
                target_delta,
                sigma,
                py_rng,
            )
            optical_particle = apply_disk_psf(absorption, disk_radius)
            if disk_radius >= 2:
                inner_sigma = max(0.8, 0.45 * disk_radius)
                outer_sigma = inner_sigma + py_rng.uniform(0.8, 2.6)
                inner = cv2.GaussianBlur(binary.astype(np.float32), (0, 0), inner_sigma)
                outer = cv2.GaussianBlur(binary.astype(np.float32), (0, 0), outer_sigma)
                ring = np.clip(outer - inner * py_rng.uniform(0.72, 0.9), 0.0, 1.0)
                optical_particle = np.maximum(
                    optical_particle,
                    ring * absorption_peak * py_rng.uniform(0.12, 0.26),
                )
            optical_particle = cv2.GaussianBlur(
                optical_particle,
                (0, 0),
                sigmaX=max(0.30, 0.22 * sigma + 0.16),
                sigmaY=max(0.30, 0.22 * sigma + 0.16),
                borderType=cv2.BORDER_REPLICATE,
            )

            clear_support = build_clear_support(binary)
            blur_mask = np.clip(optical_particle / max(float(optical_particle.max()), 1e-6), 0.0, 1.0)
            defocus_support = build_optical_support(
                binary.astype(np.float32),
                blur_mask,
                eq_diameter_px=target_eq,
                sigma=sigma,
                rng=py_rng,
            )
            if sigma >= 1.0:
                extra_support = cv2.GaussianBlur(
                    binary.astype(np.float32),
                    (0, 0),
                    sigmaX=max(0.4, 0.30 * sigma + 0.24),
                    sigmaY=max(0.4, 0.30 * sigma + 0.24),
                    borderType=cv2.BORDER_REPLICATE,
                )
                defocus_support = np.clip(np.maximum(defocus_support, 0.78 * extra_support), 0.0, 1.0)

            clear_canvas[y:y + h, x:x + w] -= absorption * clear_support
            defocus_canvas[y:y + h, x:x + w] -= optical_particle * defocus_support

            if sigma >= 1.4:
                spread = cv2.GaussianBlur(
                    defocus_support,
                    (0, 0),
                    sigmaX=max(0.5, 0.24 * sigma),
                    sigmaY=max(0.5, 0.24 * sigma),
                    borderType=cv2.BORDER_REPLICATE,
                )
                if float(spread.max()) > 1e-6:
                    spread /= float(spread.max())
                spread = np.clip(spread - 0.06, 0.0, 1.0)
                defocus_canvas[y:y + h, x:x + w] -= optical_particle * spread * min(0.18, 0.028 * sigma)

            if group == "large" and sigma >= 2.0 and float(render_args.halo_strength) > 0:
                halo = cv2.GaussianBlur(defocus_support, (0, 0), 0.8 + 0.25 * sigma)
                if halo.max() > 1e-6:
                    halo /= halo.max()
                halo = np.clip(halo - 0.34, 0.0, 1.0)
                defocus_canvas[y:y + h, x:x + w] -= optical_particle * halo * float(render_args.halo_strength)

            true_mask[y:y + h, x:x + w] = np.maximum(true_mask[y:y + h, x:x + w], binary * 255)
            occupancy[y:y + h, x:x + w] = np.maximum(occupancy[y:y + h, x:x + w], binary)
            overlap_map[y:y + h, x:x + w] += binary.astype(np.uint16)
            defocus_map[y:y + h, x:x + w] = np.maximum(defocus_map[y:y + h, x:x + w], defocus_support * sigma)
            defocus_support_mask[y:y + h, x:x + w] = np.maximum(
                defocus_support_mask[y:y + h, x:x + w],
                (defocus_support >= 0.18).astype(np.uint8) * 255,
            )
            if sigma >= float(render_args.defocus_threshold):
                defocus_mask[y:y + h, x:x + w] = np.maximum(
                    defocus_mask[y:y + h, x:x + w],
                    (defocus_support >= 0.22).astype(np.uint8) * 255,
                )

            score_patch = (optical_particle * np.clip(defocus_support, 0.0, 1.0)).astype(np.float32)
            score_roi = visible_score_map[y:y + h, x:x + w]
            id_roi = instance_index_map[y:y + h, x:x + w]
            takeover = (binary > 0) & (score_patch > score_roi)
            score_roi[takeover] = score_patch[takeover]
            id_roi[takeover] = instance_id

            particle_records.append(
                {
                    "sample_id": sample_id,
                    "x": x,
                    "y": y,
                    "width": w,
                    "height": h,
                    "equivalent_diameter_px": equivalent_diameter(int(binary.sum())),
                    "target_mean_delta": target_delta,
                    "shape_mode": shape_mode,
                    "source_type": "mainline-instance-procedural-v1",
                    "particle_group": group,
                    "focus_group": focus_group,
                    "axial_depth": z,
                    "sigma_physics": sigma_physics,
                    "sigma_stats": sigma_stats,
                    "defocus_sigma": sigma,
                }
            )
            instance_meta[instance_id] = {
                "sample_id": sample_id,
                "placement_x": x,
                "placement_y": y,
                "placement_width": w,
                "placement_height": h,
                "particle_group": group,
                "focus_group": focus_group,
                "shape_mode": shape_mode,
                "axial_depth": z,
                "defocus_sigma": sigma,
                "sigma_physics": sigma_physics,
                "sigma_stats": sigma_stats,
                "target_mean_delta": target_delta,
                "requested_equivalent_diameter_px": target_eq,
            }
            instance_id += 1

        clear_canvas_u8 = finalize_clear_image_mainline(clear_canvas)
        defocus_canvas_u8 = finalize_defocused_image_mainline(defocus_canvas, render_args, py_rng)
        defocus_map_u16 = np.round(
            np.clip(defocus_map / max(float(render_args.defocus_range[1]), 1e-6), 0.0, 1.0) * 65535.0
        ).astype(np.uint16)
        defocus_map_vis = scalar_to_u8_visualization(defocus_map)
        overlap_map_u16 = np.clip(overlap_map, 0, 65535).astype(np.uint16)
        center_map = build_center_heatmap(instance_index_map)
        clear_defocus_absdiff = float(np.mean(np.abs(clear_canvas_u8.astype(np.float32) - defocus_canvas_u8.astype(np.float32))))
        fg = true_mask > 0
        clear_defocus_fg_absdiff = float(
            np.mean(np.abs(clear_canvas_u8[fg].astype(np.float32) - defocus_canvas_u8[fg].astype(np.float32)))
        ) if np.any(fg) else 0.0

        image_id = f"{sample_id.replace('#', 's')}_{index:05d}"
        defocused_path = out / "defocused_images" / f"{image_id}.png"
        clear_path = out / "clear_images" / f"{image_id}.png"
        true_mask_path = out / "true_masks" / f"{image_id}.png"
        defocus_map_path = out / "defocus_maps" / f"{image_id}.png"
        defocus_map_vis_path = out / "defocus_map_visualizations" / f"{image_id}.png"
        defocus_mask_path = out / "defocus_masks" / f"{image_id}.png"
        defocus_support_mask_path = out / "defocus_support_masks" / f"{image_id}.png"
        overlap_map_path = out / "overlap_maps" / f"{image_id}.png"
        overlap_vis_path = out / "overlap_visualizations" / f"{image_id}.png"
        instance_map_path = out / "instance_index_maps" / f"{image_id}.png"
        instance_vis_path = out / "instance_index_visualizations" / f"{image_id}.png"
        center_map_path = out / "center_maps" / f"{image_id}.png"
        annotation_path = out / "instance_annotations" / f"{image_id}.json"

        save_u8(defocused_path, defocus_canvas_u8)
        save_u8(clear_path, clear_canvas_u8)
        save_u8(true_mask_path, true_mask)
        save_u16(defocus_map_path, defocus_map_u16)
        save_u8(defocus_map_vis_path, defocus_map_vis)
        save_u8(defocus_mask_path, defocus_mask)
        save_u8(defocus_support_mask_path, defocus_support_mask)
        save_u16(overlap_map_path, overlap_map_u16)
        save_overlap_visualization(overlap_vis_path, overlap_map_u16)
        save_instance_index_map(instance_map_path, instance_index_map)
        save_instance_index_visualization(instance_vis_path, instance_index_map)
        save_u8(center_map_path, np.round(center_map * 255.0).astype(np.uint8))

        step_outputs = {}
        if args.export_steps:
            step_outputs = export_simulation_steps(
                out / "simulation_steps" / image_id,
                background=background,
                clear_canvas=clear_canvas,
                defocus_canvas=defocus_canvas,
                defocused_image=defocus_canvas_u8,
                true_mask=true_mask,
                defocus_support_mask=defocus_support_mask,
                defocus_map_visualization=defocus_map_vis,
                overlap_map=overlap_map_u16,
                instance_index_map=instance_index_map,
                center_map=center_map,
            )

        instance_records = []
        for record in extract_instance_records(instance_index_map):
            meta = instance_meta.get(int(record["instance_id"]), {})
            merged = {**meta, **record}
            merged["image_id"] = image_id
            instance_records.append(merged)
            particle_rows.append(merged)
        write_json(annotation_path, {"image_id": image_id, "instances": instance_records})

        manifest.append(
            {
                "id": image_id,
                "sample_id": sample_id,
                "background_mode": background_mode,
                "background_source": background_source,
                "background_foreground_fraction": background_foreground_fraction,
                "particle_count_requested": particle_total,
                "particle_count_used": len(particle_records),
                "visible_instance_count": len(instance_records),
                "defocused_image": str(defocused_path),
                "clear_image": str(clear_path),
                "true_mask": str(true_mask_path),
                "defocus_map": str(defocus_map_path),
                "defocus_map_visualization": str(defocus_map_vis_path),
                "defocus_mask": str(defocus_mask_path),
                "defocus_support_mask": str(defocus_support_mask_path),
                "overlap_map": str(overlap_map_path),
                "overlap_visualization": str(overlap_vis_path),
                "instance_index_map": str(instance_map_path),
                "instance_index_visualization": str(instance_vis_path),
                "center_map": str(center_map_path),
                "instance_annotation": str(annotation_path),
                "defocus_threshold": render_args.defocus_threshold,
                "clear_defocus_mean_abs_diff": clear_defocus_absdiff,
                "clear_defocus_foreground_mean_abs_diff": clear_defocus_fg_absdiff,
                "simulation_step_outputs": step_outputs,
                "particle_records": particle_records,
                "instance_records": instance_records,
            }
        )
        print(
            f"[instance-mainline] created {index + 1}/{args.count}: {image_id} "
            f"with {len(instance_records)} visible instances",
            flush=True,
        )

    write_particles_csv(out / "particles.csv", particle_rows)
    write_json(
        out / "manifest.json",
        {
            "dataset_root": str(args.dataset_root),
            "background_slices_root": str(args.background_slices_root),
            "stats_file": str(args.stats_file),
            "count": args.count,
            "sample_mode": args.sample_mode,
            "sample_id": args.sample_id,
            "canvas_size": [canvas_w, canvas_h],
            "background_processing": {
                "tone_mode": args.background_tone_mode,
                "camera_texture": args.background_camera_texture,
                "close_kernel": args.background_close_kernel,
                "smooth_sigma": args.background_smooth_sigma,
                "residual_detail": args.background_detail,
            },
            "export_steps": bool(args.export_steps),
            "channel_semantics": {
                "clear_image": "Same background and particle layout as defocused_image, rendered with near-focus particle support and without defocus spread.",
                "defocused_image": "Same cleaned background and particle layout as clear_image, rendered with depth-dependent blur, support expansion, and imaging degradation.",
                "true_mask": "Binary occupancy mask for all simulated particles. Cleaned real-background texture is not treated as particle supervision.",
                "defocus_map": "Continuous defocus-strength map over all particles, including mildly defocused regions.",
                "defocus_map_visualization": "8-bit contrast-stretched visualization of defocus_map for quick inspection.",
                "defocus_mask": "Binary strong-defocus supervision map, thresholded from defocus support when sigma exceeds defocus_threshold.",
                "defocus_support_mask": "Binary all-particle optical-support mask in the defocused image domain, regardless of whether defocus is mild or strong.",
                "overlap_map": "Uint16 overlap-count map in the true particle support domain.",
                "overlap_visualization": "Contrast-stretched visualization of overlap_map for quick inspection.",
                "instance_index_map": "Uint16 instance-id map over the visible particle support used for instance decoding and sizing.",
                "instance_index_visualization": "Colorized visualization of instance_index_map for quick inspection.",
            },
            "items": manifest,
        },
    )
    print(f"[instance-mainline] done: saved outputs to {out}", flush=True)


if __name__ == "__main__":
    main()
