#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import cv2
import numpy as np

from from_scratch_defocus_sim import (
    add_camera_texture,
    apply_disk_psf,
    build_optical_support,
    choose_background_patch,
    equivalent_diameter,
    group_images_by_sample,
    load_real_stats,
    normalize_to_target,
    save_u16,
    save_u8,
    write_json,
)


SCRIPT_DIR = Path(__file__).resolve().parent
PROGRAM_DIR = SCRIPT_DIR.parent
PAPER_DIR = PROGRAM_DIR.parent
WORKSPACE_DIR = PAPER_DIR.parent
DEFAULT_REAL_DATASET_ROOT = WORKSPACE_DIR / "五个样品摇匀10组照片"

GROUP_CONFIGS = {
    "small": {
        "shape_modes": ("dot", "ellipse", "chip"),
        "overlap_boost": 0.05,
    },
    "medium": {
        "shape_modes": ("ellipse", "chip", "cluster"),
        "overlap_boost": 0.12,
    },
    "large": {
        "shape_modes": ("cluster", "agglo"),
        "overlap_boost": 0.22,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Procedural optical simulator: direct slice background + procedural particles + physics-informed labels."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_REAL_DATASET_ROOT)
    parser.add_argument("--background-slices-root", type=Path, default=None)
    parser.add_argument("--stats-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--sample-mode", choices=("single", "mixed"), default="single")
    parser.add_argument("--sample-id", type=str, default="")
    parser.add_argument("--canvas-size", type=int, nargs=2, default=(1024, 1024), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--particles-range", type=int, nargs=2, default=(650, 950), metavar=("MIN", "MAX"))
    parser.add_argument("--particle-density-scale", type=float, default=1.06)
    parser.add_argument(
        "--group-weights",
        type=float,
        nargs=3,
        default=(0.78, 0.17, 0.05),
        metavar=("SMALL", "MEDIUM", "LARGE"),
    )
    parser.add_argument("--scale-jitter", type=float, nargs=2, default=(0.94, 1.08), metavar=("MIN", "MAX"))
    parser.add_argument("--background-sigma", type=float, default=30.0)
    parser.add_argument("--background-detail", type=float, default=0.20)
    parser.add_argument("--background-close-kernel", type=int, default=5)
    parser.add_argument("--background-smooth-sigma", type=float, default=5.0)
    parser.add_argument("--background-candidate-tries", type=int, default=6)
    parser.add_argument("--background-inpaint-radius", type=int, default=5)
    parser.add_argument("--background-mask-dilate", type=int, default=7)
    parser.add_argument("--background-target-mean", type=float, default=154.0)
    parser.add_argument("--background-target-std", type=float, default=21.0)
    parser.add_argument("--camera-fog-sigma", type=float, default=22.0)
    parser.add_argument("--camera-fog-strength", type=float, default=4.5)
    parser.add_argument("--camera-column-sigma", type=float, default=5.5)
    parser.add_argument("--camera-column-strength", type=float, default=11.0)
    parser.add_argument("--camera-micro-column-strength", type=float, default=1.8)
    parser.add_argument("--camera-sensor-noise-std", type=float, default=3.0)
    parser.add_argument("--camera-row-noise-std", type=float, default=0.7)
    parser.add_argument("--camera-poisson-scale", type=float, default=0.08)
    parser.add_argument("--camera-post-blur-prob", type=float, default=0.25)
    parser.add_argument(
        "--camera-post-blur-sigma-range",
        type=float,
        nargs=2,
        default=(0.6, 1.3),
        metavar=("MIN", "MAX"),
    )
    parser.add_argument("--noise-std", type=float, default=0.9)
    parser.add_argument("--final-blur-sigma", type=float, default=0.20)
    parser.add_argument("--defocus-range", type=float, nargs=2, default=(0.0, 8.0), metavar=("MIN", "MAX"))
    parser.add_argument("--defocus-threshold", type=float, default=2.0)
    parser.add_argument("--depth-range", type=float, nargs=2, default=(-1.0, 1.0), metavar=("MIN", "MAX"))
    parser.add_argument("--depth-falloff", type=float, default=1.20)
    parser.add_argument("--diameter-reference", type=float, default=22.0)
    parser.add_argument("--diameter-exponent", type=float, default=0.65)
    parser.add_argument("--defocus-floor", type=float, default=0.10)
    parser.add_argument("--stats-blend-weight", type=float, default=0.22)
    parser.add_argument("--halo-strength", type=float, default=0.004)
    parser.add_argument("--max-overlap-fraction", type=float, default=0.38)
    parser.add_argument("--placement-attempts", type=int, default=45)
    parser.add_argument("--cluster-prob", type=float, default=0.72)
    parser.add_argument("--cluster-count-range", type=int, nargs=2, default=(14, 28), metavar=("MIN", "MAX"))
    parser.add_argument(
        "--cluster-sigma-range",
        type=float,
        nargs=2,
        default=(18.0, 95.0),
        metavar=("MIN", "MAX"),
    )
    parser.add_argument("--edge-margin", type=int, default=20)
    return parser.parse_args()


def classify_group(eq_diameter_px: float) -> str:
    if eq_diameter_px < 8.0:
        return "small"
    if eq_diameter_px < 18.0:
        return "medium"
    return "large"


def odd_kernel_size(value: int) -> int:
    return max(1, int(value) | 1)


def load_background_slice_groups(root: Path | None) -> dict[str, list[Path]]:
    if root is None or not root.exists():
        return {}
    return group_images_by_sample(root)


def sample_particle_total(
    sample_stats: dict | None,
    canvas_area: float,
    rng: random.Random,
    args: argparse.Namespace,
) -> int:
    if sample_stats is None:
        return rng.randint(args.particles_range[0], args.particles_range[1])
    counts = sample_stats.get("image_particle_counts") or []
    image_area = float(sample_stats.get("image_area") or 1.0)
    if not counts:
        return rng.randint(args.particles_range[0], args.particles_range[1])
    ref_count = float(rng.choice(counts))
    scaled = ref_count * (canvas_area / image_area) * float(args.particle_density_scale)
    count = max(1, int(round(scaled * rng.uniform(0.93, 1.07))))
    return int(np.clip(count, args.particles_range[0], args.particles_range[1]))


def sample_particle_group(rng: random.Random, args: argparse.Namespace) -> str:
    weights = np.asarray(args.group_weights, dtype=np.float64)
    weights = np.clip(weights, 1e-6, None)
    weights = weights / weights.sum()
    return rng.choices(["small", "medium", "large"], weights=weights.tolist(), k=1)[0]


def sample_target_diameter(
    sample_stats: dict | None,
    group: str,
    rng: random.Random,
    args: argparse.Namespace,
) -> float:
    if sample_stats is None:
        if group == "small":
            return rng.uniform(4.8, 9.2)
        if group == "medium":
            return rng.uniform(8.5, 17.5)
        return rng.uniform(16.0, 28.0)
    diameters = sample_stats.get("eq_diameter_px") or []
    if not diameters:
        return sample_target_diameter(None, group, rng, args)
    arr = np.asarray(diameters, dtype=np.float32)
    q35 = float(np.quantile(arr, 0.35))
    q75 = float(np.quantile(arr, 0.75))
    if group == "small":
        pool = arr[arr <= q35]
    elif group == "medium":
        pool = arr[(arr > q35) & (arr <= q75)]
    else:
        pool = arr[arr > q75]
    if pool.size == 0:
        pool = arr
    return max(
        1.5,
        float(rng.choice(pool.tolist())) * rng.uniform(args.scale_jitter[0], args.scale_jitter[1]),
    )


def sample_target_delta(sample_stats: dict | None, rng: random.Random) -> float:
    if sample_stats is None:
        return rng.uniform(10.0, 28.0)
    values = sample_stats.get("mean_delta") or []
    if not values:
        return rng.uniform(10.0, 28.0)
    return float(rng.choice(values))


def sample_stats_sigma(
    sample_stats: dict | None,
    rng: random.Random,
    args: argparse.Namespace,
) -> float | None:
    if sample_stats is None:
        return None
    proxies = sample_stats.get("blur_proxy") or []
    summary = (sample_stats.get("summaries") or {}).get("blur_proxy") or {}
    if not proxies:
        return None
    low_proxy = float(summary.get("q10", min(proxies)))
    high_proxy = float(summary.get("q90", max(proxies)))
    proxy = float(rng.choice(proxies))
    if high_proxy <= low_proxy:
        normalized = 0.5
    else:
        normalized = (proxy - low_proxy) / (high_proxy - low_proxy)
    normalized = float(np.clip(normalized, 0.0, 1.0))
    low_sigma, high_sigma = float(args.defocus_range[0]), float(args.defocus_range[1])
    return low_sigma + normalized * (high_sigma - low_sigma)


def depth_to_sigma(axial_depth: float, eq_diameter_px: float, args: argparse.Namespace) -> float:
    low, high = float(args.defocus_range[0]), float(args.defocus_range[1])
    diameter_term = (
        max(eq_diameter_px, 1e-3) / max(float(args.diameter_reference), 1e-3)
    ) ** float(args.diameter_exponent)
    depth_term = abs(axial_depth) ** float(args.depth_falloff)
    sigma = float(args.defocus_floor) + (high - float(args.defocus_floor)) * diameter_term * depth_term
    return float(np.clip(sigma, low, high))


def sample_axial_depth(group: str, rng: random.Random, args: argparse.Namespace) -> tuple[float, str]:
    low, high = float(args.depth_range[0]), float(args.depth_range[1])
    if group == "small":
        if rng.random() < 0.72:
            return float(np.clip(rng.gauss(0.0, 0.18), low, high)), "near"
        return float(np.clip(rng.gauss(0.0, 0.45), low, high)), "mid"
    if group == "medium":
        if rng.random() < 0.58:
            return float(np.clip(rng.gauss(0.0, 0.28), low, high)), "near"
        return float(np.clip(rng.gauss(0.0, 0.62), low, high)), "mid"
    if rng.random() < 0.38:
        return float(np.clip(rng.gauss(0.0, 0.52), low, high)), "mid"
    return float(np.clip(rng.gauss(0.0, 0.84), low, high)), "far"


def choose_shape_mode(group: str, eq_diameter_px: float, rng: random.Random) -> str:
    if group == "small":
        if eq_diameter_px < 7.0:
            return "dot"
        return rng.choices(["dot", "ellipse", "chip"], weights=[0.42, 0.38, 0.20], k=1)[0]
    if group == "medium":
        return rng.choices(["ellipse", "chip", "cluster"], weights=[0.42, 0.28, 0.30], k=1)[0]
    return rng.choices(["cluster", "agglo"], weights=[0.52, 0.48], k=1)[0]


def create_small_mask(eq_diameter_px: float, mode: str, rng: random.Random) -> np.ndarray:
    radius = max(2, int(round(0.5 * eq_diameter_px * rng.uniform(0.85, 1.15))))
    size = max(16, radius * 6)
    mask = np.zeros((size, size), dtype=np.uint8)
    cx = size // 2
    cy = size // 2
    if mode == "dot":
        rr = max(1, int(round(radius * rng.uniform(0.9, 1.2))))
        cv2.circle(mask, (cx, cy), rr, 1, -1)
    elif mode == "ellipse":
        axes = (
            max(1, int(round(radius * rng.uniform(0.9, 1.4)))),
            max(1, int(round(radius * rng.uniform(0.65, 1.05)))),
        )
        angle = float(rng.uniform(0.0, 180.0))
        cv2.ellipse(mask, (cx, cy), axes, angle, 0, 360, 1, -1)
    else:
        pts = []
        count = rng.randint(6, 10)
        angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
        for angle in angles:
            rr = radius * rng.uniform(0.72, 1.22)
            pts.append([int(cx + rr * math.cos(angle)), int(cy + rr * math.sin(angle))])
        cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 1)
        if rng.random() < 0.5:
            tiny_r = max(1, radius // 2)
            off = int(radius * rng.uniform(0.6, 1.1))
            cv2.circle(mask, (cx + off, cy), tiny_r, 1, -1)
    return mask.astype(np.float32)


def create_large_mask(eq_diameter_px: float, mode: str, rng: random.Random) -> np.ndarray:
    radius = max(4, int(round(0.5 * eq_diameter_px * rng.uniform(0.90, 1.12))))
    size = max(24, radius * 8)
    mask = np.zeros((size, size), dtype=np.uint8)
    cx = size // 2
    cy = size // 2
    if mode == "ellipse":
        axes = (
            max(2, int(round(radius * rng.uniform(0.95, 1.45)))),
            max(2, int(round(radius * rng.uniform(0.60, 1.10)))),
        )
        angle = float(rng.uniform(0.0, 180.0))
        cv2.ellipse(mask, (cx, cy), axes, angle, 0, 360, 1, -1)
    elif mode == "cluster":
        for _ in range(rng.randint(3, 6)):
            off_r = radius * rng.uniform(0.0, 1.2)
            off_a = rng.uniform(0.0, 2.0 * math.pi)
            ccx = int(cx + off_r * math.cos(off_a))
            ccy = int(cy + off_r * math.sin(off_a))
            rr = max(2, int(round(radius * rng.uniform(0.45, 0.9))))
            ax1 = max(2, int(round(rr * rng.uniform(0.9, 1.5))))
            ax2 = max(2, int(round(rr * rng.uniform(0.6, 1.1))))
            angle = float(rng.uniform(0.0, 180.0))
            cv2.ellipse(mask, (ccx, ccy), (ax1, ax2), angle, 0, 360, 1, -1)
    else:
        pts = []
        count = rng.randint(9, 16)
        angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
        for angle in angles:
            rr = radius * rng.uniform(0.65, 1.35)
            pts.append([int(cx + rr * math.cos(angle)), int(cy + rr * math.sin(angle))])
        cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 1)
        if rng.random() < 0.65:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask = cv2.dilate(mask, kernel, iterations=rng.randint(1, 2))
    return mask.astype(np.float32)


def create_geometry_mask(eq_diameter_px: float, group: str, rng: random.Random) -> tuple[np.ndarray, str]:
    mode = choose_shape_mode(group, eq_diameter_px, rng)
    if group == "small":
        return create_small_mask(eq_diameter_px, mode, rng), mode
    return create_large_mask(eq_diameter_px, mode, rng), mode


def soften_mask(mask: np.ndarray, rng: random.Random) -> np.ndarray:
    mask_f = mask.astype(np.float32)
    sigma = rng.uniform(0.35, 1.1)
    soft = cv2.GaussianBlur(mask_f, (0, 0), sigma)
    if soft.max() > 1e-6:
        soft /= soft.max()
    if rng.random() < 0.55:
        edge_noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 0.08, soft.shape).astype(np.float32)
        edge_noise = cv2.GaussianBlur(edge_noise, (0, 0), rng.uniform(0.6, 1.4))
        soft = np.clip(soft + edge_noise * (soft > 0.04), 0.0, 1.0)
    return soft


def build_internal_texture(shape: tuple[int, int], particle_type: str, rng: random.Random) -> np.ndarray:
    coarse_size = 10 if particle_type == "small" else 18
    coarse = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 1.0, (coarse_size, coarse_size)).astype(np.float32)
    coarse = cv2.resize(coarse, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    coarse = cv2.GaussianBlur(
        coarse,
        (0, 0),
        0.9 if particle_type == "small" else rng.uniform(1.2, 2.4),
    )
    coarse -= coarse.mean()
    coarse_std = float(coarse.std())
    if coarse_std > 1e-6:
        coarse /= coarse_std
    fine = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 1.0, shape).astype(np.float32)
    fine = cv2.GaussianBlur(fine, (0, 0), 0.55 if particle_type == "small" else 0.95)
    fine *= 0.35 if particle_type == "small" else 0.55
    return coarse + fine


def geometry_to_absorption(
    mask: np.ndarray,
    particle_type: str,
    disk_radius: int,
    target_delta: float,
    sigma: float,
    rng: random.Random,
) -> tuple[np.ndarray, float]:
    mask_f = soften_mask(mask, rng)
    solid_mask = (mask_f > 0.14).astype(np.uint8)
    dist = cv2.distanceTransform(solid_mask, cv2.DIST_L2, 5)
    if dist.max() < 1e-6:
        peak = float(target_delta * rng.uniform(1.4, 2.0))
        return mask_f * peak, peak

    dist /= dist.max()
    edge_band = np.clip(mask_f - cv2.GaussianBlur(mask_f, (0, 0), 1.1), 0.0, 1.0)
    texture = build_internal_texture(mask_f.shape, particle_type, rng)

    if particle_type == "small":
        peak = float(target_delta) * rng.uniform(2.3, 3.2)
        field = np.power(dist, rng.uniform(0.24, 0.45)) * peak
        field *= rng.uniform(0.82, 1.02)
        if rng.random() < 0.35:
            erosion = cv2.erode(solid_mask, np.ones((3, 3), np.uint8), iterations=1).astype(np.float32)
            field = np.maximum(field, erosion * peak * rng.uniform(0.35, 0.55))
    elif particle_type == "medium":
        peak = float(target_delta) * rng.uniform(1.55, 2.05)
        field = np.power(dist, rng.uniform(0.55, 0.90)) * peak
    else:
        peak = float(target_delta) * rng.uniform(1.15, 1.55)
        smooth = cv2.GaussianBlur(dist, (0, 0), rng.uniform(1.6, 3.0))
        if smooth.max() > 1e-6:
            smooth /= smooth.max()
        field = np.power(smooth, rng.uniform(0.8, 1.25)) * peak
        if disk_radius >= 3 or sigma >= 2.5:
            halo = cv2.GaussianBlur(mask_f, (0, 0), 1.4 + 0.45 * max(disk_radius, 1))
            if halo.max() > 1e-6:
                halo /= halo.max()
            field = np.maximum(field, halo * peak * rng.uniform(0.35, 0.52))

    modulation = 1.0 + texture * (0.06 if particle_type == "small" else 0.10)
    if particle_type != "small":
        modulation += edge_band * rng.uniform(0.08, 0.2)
    field *= np.clip(modulation, 0.62, 1.42)
    field *= mask_f
    field = np.clip(field, 0.0, 255.0)
    return field.astype(np.float32), float(peak)


def build_cluster_anchors(
    canvas_w: int,
    canvas_h: int,
    rng: random.Random,
    args: argparse.Namespace,
) -> list[tuple[int, int, float]]:
    count = rng.randint(int(args.cluster_count_range[0]), int(args.cluster_count_range[1]))
    anchors: list[tuple[int, int, float]] = []
    margin = int(args.edge_margin)
    for _ in range(count):
        anchors.append(
            (
                rng.randint(margin, max(margin + 1, canvas_w - margin - 1)),
                rng.randint(margin, max(margin + 1, canvas_h - margin - 1)),
                rng.uniform(float(args.cluster_sigma_range[0]), float(args.cluster_sigma_range[1])),
            )
        )
    return anchors


def place_particle(
    binary: np.ndarray,
    occupancy: np.ndarray,
    cluster_anchors: list[tuple[int, int, float]],
    overlap_prob: float,
    rng: random.Random,
    args: argparse.Namespace,
    canvas_w: int,
    canvas_h: int,
) -> tuple[int, int] | None:
    h, w = binary.shape
    radius = max(h, w) // 2
    occupied_exists = bool(np.any(occupancy > 0))
    for _ in range(int(args.placement_attempts)):
        use_cluster = cluster_anchors and rng.random() < float(args.cluster_prob)
        if use_cluster:
            anchor_x, anchor_y, sigma = cluster_anchors[rng.randrange(len(cluster_anchors))]
            cx = int(round(rng.gauss(anchor_x, sigma)))
            cy = int(round(rng.gauss(anchor_y, sigma)))
        elif occupied_exists and rng.random() < overlap_prob:
            ys, xs = np.where(occupancy > 0)
            idx = rng.randrange(len(xs))
            cx = int(xs[idx] + rng.randint(-radius * 2, radius * 2 + 1))
            cy = int(ys[idx] + rng.randint(-radius * 2, radius * 2 + 1))
        else:
            cx = rng.randint(radius, max(radius + 1, canvas_w - radius - 1))
            cy = rng.randint(radius, max(radius + 1, canvas_h - radius - 1))

        x = cx - w // 2
        y = cy - h // 2
        if x < 0 or y < 0 or x + w > canvas_w or y + h > canvas_h:
            continue
        occ_roi = occupancy[y:y + h, x:x + w]
        overlap = int((occ_roi & binary).sum())
        if overlap / max(int(binary.sum()), 1) > float(args.max_overlap_fraction):
            continue
        return x, y
    return None


def clean_background_from_slice(
    gray: np.ndarray,
    args: argparse.Namespace,
    rng: random.Random,
) -> np.ndarray:
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    gray_f = gray_u8.astype(np.float32)
    source_mean = float(gray_f.mean())
    coarse = cv2.GaussianBlur(gray_f, (0, 0), max(6.0, float(args.background_smooth_sigma) * 1.8))
    dark_residual = np.clip(coarse - gray_f, 0.0, None)
    residual_threshold = max(6.0, float(np.percentile(dark_residual, 92.0)))
    dark_mask = (dark_residual >= residual_threshold).astype(np.uint8) * 255
    very_dark_threshold = float(np.percentile(gray_f, 7.0))
    dark_mask = np.maximum(dark_mask, (gray_f <= very_dark_threshold).astype(np.uint8) * 255)
    dilate_size = max(3, odd_kernel_size(int(getattr(args, "background_mask_dilate", 7))))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
    dark_mask = cv2.dilate(dark_mask, dilate_kernel, iterations=1)
    inpaint_radius = max(1, int(getattr(args, "background_inpaint_radius", 5)))
    bg = cv2.inpaint(gray_u8, dark_mask, inpaint_radius, cv2.INPAINT_TELEA).astype(np.float32)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (odd_kernel_size(args.background_close_kernel), odd_kernel_size(args.background_close_kernel)),
    )
    bg = cv2.morphologyEx(bg, cv2.MORPH_CLOSE, kernel)
    smooth = cv2.GaussianBlur(bg, (0, 0), max(0.8, float(args.background_smooth_sigma)))
    detail = float(np.clip(getattr(args, "background_detail", 0.20), 0.0, 1.0))
    base = (1.0 - detail) * smooth + detail * bg
    tone_mode = getattr(args, "background_tone_mode", "fixed")
    if tone_mode == "source":
        # Preserve source brightness without restoring contrast from the removed particles.
        base = base + (source_mean - float(base.mean()))
    else:
        base = normalize_to_target(
            base,
            float(args.background_target_mean),
            float(args.background_target_std),
        )
    texture_mode = getattr(args, "background_camera_texture", "synthetic")
    if texture_mode == "none":
        # Preserve RNG progression so disabling appearance texture does not alter particle layout or labels.
        _ = add_camera_texture(np.zeros_like(base), args, rng)
        return base
    if texture_mode == "low_frequency":
        # Retain the cleaned background while adding only a faint illumination-scale variation.
        h, w = base.shape
        fog = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 1.0, (72, 72)).astype(np.float32)
        fog = cv2.resize(fog, (w, h), interpolation=cv2.INTER_CUBIC)
        fog = cv2.GaussianBlur(fog, (0, 0), max(12.0, float(args.camera_fog_sigma)))
        fog_std = max(float(fog.std()), 1e-6)
        return base + fog * (1.25 / fog_std)
    return add_camera_texture(base, args, rng)


def choose_background_canvas(
    sample_id: str,
    slice_groups: dict[str, list[Path]],
    raw_groups: dict[str, list[Path]],
    canvas_w: int,
    canvas_h: int,
    args: argparse.Namespace,
    rng: random.Random,
) -> tuple[np.ndarray, str, float, str]:
    if slice_groups:
        candidates = slice_groups.get(sample_id)
        if not candidates:
            all_paths = [path for paths in slice_groups.values() for path in paths]
            candidates = all_paths
        if candidates:
            slice_path = rng.choice(candidates)
            gray = cv2.imread(str(slice_path), cv2.IMREAD_GRAYSCALE)
            if gray is not None:
                if gray.shape != (canvas_h, canvas_w):
                    gray = cv2.resize(gray, (canvas_w, canvas_h), interpolation=cv2.INTER_AREA)
                return (
                    clean_background_from_slice(gray, args, rng),
                    slice_path.name,
                    0.0,
                    "prepared-real-slices",
                )

    background_path = rng.choice(raw_groups[sample_id])
    background, background_source, background_foreground_fraction = choose_background_patch(
        image_path=background_path,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        sigma=args.background_sigma,
        detail_strength=args.background_detail,
        close_kernel=args.background_close_kernel,
        smooth_sigma=args.background_smooth_sigma,
        candidate_tries=args.background_candidate_tries,
        inpaint_radius=args.background_inpaint_radius,
        mask_dilate=args.background_mask_dilate,
        target_mean=float(args.background_target_mean),
        target_std=float(args.background_target_std),
        camera_texture=True,
        args=args,
        rng=rng,
    )
    return background, background_source, background_foreground_fraction, "raw-cleaned-patches"


def finalize_clear_image(gray: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    out = normalize_to_target(
        np.clip(gray, 0.0, 255.0),
        float(args.background_target_mean),
        float(args.background_target_std) + 2.0,
    )
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def finalize_defocused_image(gray: np.ndarray, args: argparse.Namespace, rng: random.Random) -> np.ndarray:
    clipped = np.clip(gray, 0.0, 255.0).astype(np.float32)
    if float(args.camera_poisson_scale) > 0:
        poisson = np.random.default_rng(rng.randint(0, 2**31 - 1)).poisson(clipped).astype(np.float32) - clipped
        clipped += poisson * float(args.camera_poisson_scale)
    residual = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 1.0, (48, 48)).astype(np.float32)
    residual = cv2.resize(residual, (clipped.shape[1], clipped.shape[0]), interpolation=cv2.INTER_CUBIC)
    residual = cv2.GaussianBlur(residual, (0, 0), rng.uniform(5.0, 10.0))
    clipped += residual * rng.uniform(0.4, 1.1)
    if rng.random() < float(args.camera_post_blur_prob):
        blur_sigma = rng.uniform(
            float(args.camera_post_blur_sigma_range[0]),
            float(args.camera_post_blur_sigma_range[1]),
        )
        clipped = cv2.GaussianBlur(clipped, (0, 0), blur_sigma)
    if float(args.final_blur_sigma) > 0:
        clipped = cv2.GaussianBlur(clipped, (0, 0), float(args.final_blur_sigma))
    if float(args.noise_std) > 0:
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(
            0.0,
            float(args.noise_std),
            size=clipped.shape,
        ).astype(np.float32)
        clipped += noise
    clipped = normalize_to_target(
        clipped,
        float(args.background_target_mean),
        float(args.background_target_std) + 4.0,
    )
    return np.clip(clipped, 0.0, 255.0).astype(np.uint8)


def render_procedural_dataset(args: argparse.Namespace) -> None:
    real_stats = load_real_stats(args.stats_file)
    raw_groups = group_images_by_sample(args.dataset_root)
    slice_groups = load_background_slice_groups(args.background_slices_root)
    if not raw_groups:
        raise SystemExit(f"No source images found under {args.dataset_root}")

    if real_stats:
        sample_ids = sorted(real_stats.get("samples", {}).keys())
    else:
        sample_ids = sorted(raw_groups.keys())
    if args.sample_id:
        if args.sample_id not in sample_ids:
            raise SystemExit(f"Sample {args.sample_id} not found in stats")
        sample_ids = [args.sample_id]

    rng = random.Random(args.seed)
    canvas_w, canvas_h = int(args.canvas_size[0]), int(args.canvas_size[1])
    canvas_area = float(canvas_w * canvas_h)
    out = args.output_dir
    for name in ("defocused_images", "clear_images", "true_masks", "defocus_maps", "defocus_masks", "overlap_maps"):
        (out / name).mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []

    for index in range(args.count):
        sample_id = sample_ids[index % len(sample_ids)] if args.sample_mode == "single" else rng.choice(sample_ids)
        sample_stats = (real_stats or {}).get("samples", {}).get(sample_id)
        background, background_source, background_foreground_fraction, background_mode = choose_background_canvas(
            sample_id,
            slice_groups,
            raw_groups,
            canvas_w,
            canvas_h,
            args,
            rng,
        )

        clear_canvas = background.copy()
        defocus_canvas = background.copy()
        true_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        defocus_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        defocus_map = np.zeros((canvas_h, canvas_w), dtype=np.float32)
        occupancy = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        overlap_map = np.zeros((canvas_h, canvas_w), dtype=np.uint16)
        particle_records: list[dict] = []
        cluster_anchors = build_cluster_anchors(canvas_w, canvas_h, rng, args)

        particle_total = sample_particle_total(sample_stats, canvas_area, rng, args)

        for _ in range(particle_total):
            group = sample_particle_group(rng, args)
            target_eq = sample_target_diameter(sample_stats, group, rng, args)
            target_delta = sample_target_delta(sample_stats, rng)
            local_mask, shape_mode = create_geometry_mask(target_eq, group, rng)
            binary = (local_mask > 0.5).astype(np.uint8)
            if binary.sum() == 0:
                continue
            h, w = binary.shape
            if h >= canvas_h or w >= canvas_w:
                continue

            overlap_prob = 0.10 + float(GROUP_CONFIGS[group]["overlap_boost"])
            placement = place_particle(
                binary,
                occupancy,
                cluster_anchors,
                overlap_prob,
                rng,
                args,
                canvas_w,
                canvas_h,
            )
            if placement is None:
                continue
            x, y = placement

            z, focus_group = sample_axial_depth(group, rng, args)
            sigma_physics = depth_to_sigma(z, target_eq, args)
            sigma_stats = sample_stats_sigma(sample_stats, rng, args)
            if sigma_stats is None:
                sigma = sigma_physics
            else:
                sigma = (1.0 - float(args.stats_blend_weight)) * sigma_physics + float(args.stats_blend_weight) * sigma_stats

            disk_radius = max(1, int(round(0.42 * sigma + 1.0)))
            absorption, absorption_peak = geometry_to_absorption(
                local_mask,
                group,
                disk_radius,
                target_delta,
                sigma,
                rng,
            )
            optical_particle = apply_disk_psf(absorption, disk_radius)
            if disk_radius >= 2:
                inner_sigma = max(0.8, 0.45 * disk_radius)
                outer_sigma = inner_sigma + rng.uniform(0.8, 2.6)
                inner = cv2.GaussianBlur(binary.astype(np.float32), (0, 0), inner_sigma)
                outer = cv2.GaussianBlur(binary.astype(np.float32), (0, 0), outer_sigma)
                ring = np.clip(outer - inner * rng.uniform(0.72, 0.9), 0.0, 1.0)
                optical_particle = np.maximum(
                    optical_particle,
                    ring * absorption_peak * rng.uniform(0.12, 0.26),
                )
            optical_particle = cv2.GaussianBlur(
                optical_particle,
                (0, 0),
                sigmaX=max(0.18, 0.10 * sigma + 0.10),
                sigmaY=max(0.18, 0.10 * sigma + 0.10),
                borderType=cv2.BORDER_REPLICATE,
            )

            clear_support = build_optical_support(
                binary.astype(np.float32),
                binary.astype(np.float32),
                eq_diameter_px=target_eq,
                sigma=0.0,
                rng=rng,
            )
            blur_mask = np.clip(optical_particle / max(float(optical_particle.max()), 1e-6), 0.0, 1.0)
            defocus_support = build_optical_support(
                binary.astype(np.float32),
                blur_mask,
                eq_diameter_px=target_eq,
                sigma=sigma,
                rng=rng,
            )

            clear_canvas[y:y + h, x:x + w] -= absorption * clear_support
            defocus_canvas[y:y + h, x:x + w] -= optical_particle * defocus_support

            if group == "large" and sigma >= 2.0 and float(args.halo_strength) > 0:
                halo = cv2.GaussianBlur(defocus_support, (0, 0), 0.8 + 0.25 * sigma)
                if halo.max() > 1e-6:
                    halo /= halo.max()
                halo = np.clip(halo - 0.34, 0.0, 1.0)
                defocus_canvas[y:y + h, x:x + w] -= optical_particle * halo * float(args.halo_strength)

            true_mask[y:y + h, x:x + w] = np.maximum(true_mask[y:y + h, x:x + w], binary * 255)
            occupancy[y:y + h, x:x + w] = np.maximum(occupancy[y:y + h, x:x + w], binary)
            overlap_map[y:y + h, x:x + w] += binary.astype(np.uint16)
            defocus_map[y:y + h, x:x + w] = np.maximum(defocus_map[y:y + h, x:x + w], defocus_support * sigma)
            if sigma >= float(args.defocus_threshold):
                defocus_mask[y:y + h, x:x + w] = np.maximum(
                    defocus_mask[y:y + h, x:x + w],
                    (defocus_support >= 0.22).astype(np.uint8) * 255,
                )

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
                    "source_type": "procedural-optical-v2",
                    "particle_group": group,
                    "focus_group": focus_group,
                    "axial_depth": z,
                    "sigma_physics": sigma_physics,
                    "sigma_stats": sigma_stats,
                    "defocus_sigma": sigma,
                }
            )

        clear_canvas_u8 = finalize_clear_image(clear_canvas, args)
        defocus_canvas_u8 = finalize_defocused_image(defocus_canvas, args, rng)
        defocus_map_u16 = np.round(
            np.clip(defocus_map / max(float(args.defocus_range[1]), 1e-6), 0.0, 1.0) * 65535.0
        ).astype(np.uint16)
        overlap_map_u16 = np.clip(overlap_map, 0, 65535).astype(np.uint16)

        image_id = f"{sample_id.replace('#', 's')}_{index:05d}"
        defocused_path = out / "defocused_images" / f"{image_id}.png"
        clear_path = out / "clear_images" / f"{image_id}.png"
        true_mask_path = out / "true_masks" / f"{image_id}.png"
        defocus_map_path = out / "defocus_maps" / f"{image_id}.png"
        defocus_mask_path = out / "defocus_masks" / f"{image_id}.png"
        overlap_map_path = out / "overlap_maps" / f"{image_id}.png"

        save_u8(defocused_path, defocus_canvas_u8)
        save_u8(clear_path, clear_canvas_u8)
        save_u8(true_mask_path, true_mask)
        save_u16(defocus_map_path, defocus_map_u16)
        save_u8(defocus_mask_path, defocus_mask)
        save_u16(overlap_map_path, overlap_map_u16)

        manifest.append(
            {
                "id": image_id,
                "sample_id": sample_id,
                "background_mode": background_mode,
                "background_source": background_source,
                "background_foreground_fraction": background_foreground_fraction,
                "particle_count_requested": particle_total,
                "particle_count_used": len(particle_records),
                "defocused_image": str(defocused_path),
                "clear_image": str(clear_path),
                "true_mask": str(true_mask_path),
                "defocus_map": str(defocus_map_path),
                "defocus_mask": str(defocus_mask_path),
                "overlap_map": str(overlap_map_path),
                "defocus_threshold": args.defocus_threshold,
                "particle_records": particle_records,
            }
        )
        print(
            f"[procedural-optical] created {index + 1}/{args.count}: {image_id} with {len(particle_records)} particles",
            flush=True,
        )

    write_json(
        out / "manifest.json",
        {
            "dataset_root": str(args.dataset_root),
            "background_slices_root": str(args.background_slices_root) if args.background_slices_root else "",
            "stats_file": str(args.stats_file),
            "count": args.count,
            "sample_mode": args.sample_mode,
            "sample_id": args.sample_id,
            "canvas_size": [canvas_w, canvas_h],
            "parameters": {
                key: (
                    str(value)
                    if isinstance(value, Path)
                    else list(value)
                    if isinstance(value, tuple)
                    else value
                )
                for key, value in vars(args).items()
            },
            "items": manifest,
        },
    )
    print(f"[procedural-optical] done: saved outputs to {out}", flush=True)


def main() -> None:
    args = parse_args()
    render_procedural_dataset(args)


if __name__ == "__main__":
    main()
