#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SCRIPT_DIR = Path(__file__).resolve().parent
PROGRAM_DIR = SCRIPT_DIR.parent
PAPER_DIR = PROGRAM_DIR.parent
WORKSPACE_DIR = PAPER_DIR.parent
DEFAULT_REAL_DATASET_ROOT = WORKSPACE_DIR / "五个样品摇匀10组照片"


@dataclass
class ParticleEntry:
    sample_id: str
    delta_path: Path
    mask_path: Path
    area: int
    width: int
    height: int
    mean_delta: float
    sharpness: float
    score: float


@dataclass
class BackgroundPatchEntry:
    sample_id: str
    patch_path: Path
    source_image: Path
    foreground_fraction: float
    mean_intensity: float
    std_intensity: float


BACKGROUND_MASK_CONFIG = {
    "background_sigma": 14.0,
    "deviation_sigma": 5.5,
    "dark_threshold": 7.5,
    "support_threshold": 4.5,
    "core_score": 1.18,
    "support_score": 0.72,
    "min_area": 10,
    "max_area": 12000,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a particle bank and render a defocus-aware synthetic dataset from the real microscopy dataset."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build-bank", help="Extract particle templates from real images.")
    build.add_argument("--dataset-root", type=Path, default=DEFAULT_REAL_DATASET_ROOT)
    build.add_argument("--output-dir", type=Path, default=PAPER_DIR / "实验结果" / "scratch_outputs" / "particle_bank")
    build.add_argument("--seed", type=int, default=7)
    build.add_argument("--sample-id", type=str, default="")
    build.add_argument("--max-images-per-sample", type=int, default=50)
    build.add_argument("--keep-per-image", type=int, default=30)
    build.add_argument("--background-sigma", type=float, default=18.0)
    build.add_argument("--deviation-sigma", type=float, default=7.0)
    build.add_argument("--dark-threshold", type=float, default=12.0)
    build.add_argument("--support-threshold", type=float, default=7.0)
    build.add_argument("--core-score", type=float, default=1.5)
    build.add_argument("--support-score", type=float, default=0.9)
    build.add_argument("--min-area", type=int, default=10)
    build.add_argument("--max-area", type=int, default=2200)
    build.add_argument("--max-width", type=int, default=140)
    build.add_argument("--max-height", type=int, default=140)
    build.add_argument("--crop-margin", type=int, default=8)
    build.add_argument("--isolation-margin", type=int, default=12)
    build.add_argument("--min-sharpness", type=float, default=1.2)
    build.add_argument("--max-hole-ratio", type=float, default=0.18)
    build.add_argument("--min-core-fill-ratio", type=float, default=0.70)
    build.add_argument("--min-core-dark-ratio", type=float, default=0.58)
    build.add_argument("--num-workers", type=int, default=1)

    stats = subparsers.add_parser("analyze-real-stats", help="Estimate per-sample particle statistics from real images.")
    stats.add_argument("--dataset-root", type=Path, default=DEFAULT_REAL_DATASET_ROOT)
    stats.add_argument("--output-path", type=Path, default=PAPER_DIR / "实验结果" / "scratch_outputs" / "real_particle_stats.json")
    stats.add_argument("--seed", type=int, default=13)
    stats.add_argument("--sample-id", type=str, default="")
    stats.add_argument("--max-images-per-sample", type=int, default=40)
    stats.add_argument("--background-sigma", type=float, default=18.0)
    stats.add_argument("--deviation-sigma", type=float, default=7.0)
    stats.add_argument("--dark-threshold", type=float, default=12.0)
    stats.add_argument("--support-threshold", type=float, default=7.0)
    stats.add_argument("--core-score", type=float, default=1.5)
    stats.add_argument("--support-score", type=float, default=0.9)
    stats.add_argument("--min-area", type=int, default=20)
    stats.add_argument("--max-area", type=int, default=3500)
    stats.add_argument("--num-workers", type=int, default=1)

    background = subparsers.add_parser(
        "build-background-bank",
        help="Slice real images into cleaned background patches for defocus rendering.",
    )
    background.add_argument("--dataset-root", type=Path, default=DEFAULT_REAL_DATASET_ROOT)
    background.add_argument("--output-dir", type=Path, default=PAPER_DIR / "实验结果" / "scratch_outputs" / "background_bank")
    background.add_argument("--seed", type=int, default=17)
    background.add_argument("--sample-id", type=str, default="")
    background.add_argument("--max-images-per-sample", type=int, default=30)
    background.add_argument("--patch-size", type=int, nargs=2, default=(1024, 1024), metavar=("WIDTH", "HEIGHT"))
    background.add_argument("--stride", type=int, nargs=2, default=(512, 512), metavar=("DX", "DY"))
    background.add_argument("--keep-per-image", type=int, default=4)
    background.add_argument("--max-foreground-fraction", type=float, default=0.35)
    background.add_argument("--detail-strength", type=float, default=0.22)
    background.add_argument("--smooth-sigma", type=float, default=4.8)
    background.add_argument("--inpaint-radius", type=int, default=5)
    background.add_argument("--mask-dilate", type=int, default=7)

    render = subparsers.add_parser("render-dataset", help="Render clear/defocus image pairs and masks.")
    render.add_argument("--dataset-root", type=Path, default=DEFAULT_REAL_DATASET_ROOT)
    render.add_argument("--bank-dir", type=Path, default=PAPER_DIR / "实验结果" / "scratch_outputs" / "particle_bank")
    render.add_argument("--background-bank-dir", type=Path, default=None)
    render.add_argument("--output-dir", type=Path, default=PAPER_DIR / "实验结果" / "scratch_outputs" / "defocus_dataset")
    render.add_argument("--stats-file", type=Path, default=None)
    render.add_argument("--sampling-mode", choices=("manual", "real-stats"), default="manual")
    render.add_argument("--stats-blend-weight", type=float, default=0.20)
    render.add_argument("--seed", type=int, default=19)
    render.add_argument("--count", type=int, default=20)
    render.add_argument("--sample-id", type=str, default="")
    render.add_argument("--canvas-size", type=int, nargs=2, default=(1024, 1024), metavar=("WIDTH", "HEIGHT"))
    render.add_argument("--particles-range", type=int, nargs=2, default=(200, 500), metavar=("MIN", "MAX"))
    render.add_argument("--scale-range", type=float, nargs=2, default=(0.35, 1.10), metavar=("MIN", "MAX"))
    render.add_argument("--darkness-range", type=float, nargs=2, default=(0.35, 1.05), metavar=("MIN", "MAX"))
    render.add_argument("--angle-range", type=float, nargs=2, default=(-180.0, 180.0), metavar=("MIN", "MAX"))
    render.add_argument("--background-sigma", type=float, default=30.0)
    render.add_argument("--background-detail", type=float, default=0.18)
    render.add_argument("--background-close-kernel", type=int, default=5)
    render.add_argument("--background-smooth-sigma", type=float, default=5.0)
    render.add_argument("--background-candidate-tries", type=int, default=6)
    render.add_argument("--background-inpaint-radius", type=int, default=5)
    render.add_argument("--background-mask-dilate", type=int, default=7)
    render.add_argument("--noise-std", type=float, default=0.9)
    render.add_argument("--final-blur-sigma", type=float, default=0.2)
    render.add_argument("--background-target-mean", type=float, default=154.0)
    render.add_argument("--background-target-std", type=float, default=21.0)
    render.add_argument("--camera-fog-sigma", type=float, default=22.0)
    render.add_argument("--camera-fog-strength", type=float, default=4.5)
    render.add_argument("--camera-column-sigma", type=float, default=5.5)
    render.add_argument("--camera-column-strength", type=float, default=11.0)
    render.add_argument("--camera-micro-column-strength", type=float, default=1.8)
    render.add_argument("--camera-sensor-noise-std", type=float, default=3.0)
    render.add_argument("--camera-row-noise-std", type=float, default=0.7)
    render.add_argument("--camera-poisson-scale", type=float, default=0.08)
    render.add_argument("--camera-post-blur-prob", type=float, default=0.25)
    render.add_argument("--camera-post-blur-sigma-range", type=float, nargs=2, default=(0.6, 1.2), metavar=("MIN", "MAX"))
    render.add_argument("--defocus-range", type=float, nargs=2, default=(0.0, 8.0), metavar=("MIN", "MAX"))
    render.add_argument("--defocus-threshold", type=float, default=2.0)
    render.add_argument("--in-focus-probability", type=float, default=0.45)
    render.add_argument("--depth-range", type=float, nargs=2, default=(-1.0, 1.0), metavar=("MIN", "MAX"))
    render.add_argument("--depth-falloff", type=float, default=1.25)
    render.add_argument("--diameter-reference", type=float, default=22.0)
    render.add_argument("--diameter-exponent", type=float, default=0.65)
    render.add_argument("--defocus-floor", type=float, default=0.15)
    render.add_argument("--center-fill-strength", type=float, default=0.86)
    render.add_argument("--disk-blur-radius-scale", type=float, default=0.75)
    render.add_argument("--disk-blend", type=float, default=0.42)
    render.add_argument("--mask-softness-scale", type=float, default=0.38)
    render.add_argument("--halo-strength", type=float, default=0.008)
    render.add_argument("--halo-width-scale", type=float, default=0.55)
    render.add_argument("--halo-threshold", type=float, default=0.14)
    render.add_argument("--absorption-blend", type=float, default=0.82)
    render.add_argument("--procedural-small-ratio", type=float, default=0.68)
    render.add_argument("--procedural-small-max-eq", type=float, default=17.5)
    render.add_argument("--max-overlap-fraction", type=float, default=0.28)
    render.add_argument("--placement-attempts", type=int, default=25)
    render.add_argument("--sample-mode", choices=("single", "mixed"), default="single")

    diffusion = subparsers.add_parser(
        "prepare-diffusion-package",
        help="Prepare a diffusion-ready conditioning package from a rendered dataset.",
    )
    diffusion.add_argument("--input-dir", type=Path, required=True)
    diffusion.add_argument("--output-dir", type=Path, default=PAPER_DIR / "实验结果" / "scratch_outputs" / "diffusion_package")
    diffusion.add_argument("--dataset-root", type=Path, default=DEFAULT_REAL_DATASET_ROOT)
    diffusion.add_argument("--include-style-refs", action="store_true")
    diffusion.add_argument("--style-refs-per-sample", type=int, default=6)
    diffusion.add_argument("--copy-files", action="store_true")
    return parser.parse_args()


def list_images(root: Path) -> list[Path]:
    paths = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
    paths.sort()
    return paths


def canonicalize_sample_id(name: str) -> str:
    match = re.search(r"([1-5])#", name)
    if match:
        return f"{match.group(1)}#"
    return name


def group_images_by_sample(root: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for sample_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        sample_id = canonicalize_sample_id(sample_dir.name)
        groups.setdefault(sample_id, []).extend(list_images(sample_dir))
    for sample_id in groups:
        groups[sample_id].sort()
    return groups


def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("L"))


def save_u8(path: Path, array: np.ndarray) -> None:
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).save(path)


def save_u16(path: Path, array: np.ndarray) -> None:
    clipped = np.clip(array, 0, 65535).astype(np.uint16)
    cv2.imwrite(str(path), clipped)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def smooth(gray: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)


def normalize_to_target(gray: np.ndarray, target_mean: float, target_std: float) -> np.ndarray:
    arr = gray.astype(np.float32)
    src_mean = float(arr.mean())
    src_std = float(arr.std())
    if src_std < 1e-6:
        src_std = 1.0
    norm = (arr - src_mean) / src_std
    return norm * float(target_std) + float(target_mean)


def add_camera_texture(gray: np.ndarray, args: argparse.Namespace, rng: random.Random) -> np.ndarray:
    h, w = gray.shape
    fog = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 1.0, (72, 72)).astype(np.float32)
    fog = cv2.resize(fog, (w, h), interpolation=cv2.INTER_CUBIC)
    fog = smooth(fog, max(1.0, float(args.camera_fog_sigma))).astype(np.float32)
    gray = gray + fog * float(args.camera_fog_strength)

    columns = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 1.0, (1, w)).astype(np.float32)
    columns = smooth(columns, max(0.8, float(args.camera_column_sigma))).astype(np.float32)
    gray = gray + np.repeat(columns, h, axis=0) * float(args.camera_column_strength)

    micro_columns = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 1.0, (1, w)).astype(np.float32)
    micro_columns = smooth(micro_columns, 1.2).astype(np.float32)
    gray = gray + np.repeat(micro_columns, h, axis=0) * float(args.camera_micro_column_strength)

    sensor_noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(
        0.0,
        float(args.camera_sensor_noise_std),
        (h, w),
    ).astype(np.float32)
    gray = gray + sensor_noise

    row_noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(
        0.0,
        float(args.camera_row_noise_std),
        (h, 1),
    ).astype(np.float32)
    gray = gray + np.repeat(row_noise, w, axis=1)
    return gray


def harmonize_background(gray: np.ndarray) -> np.ndarray:
    arr = gray.astype(np.float32)
    broad = smooth(arr, 10.0).astype(np.float32)
    very_broad = smooth(arr, 26.0).astype(np.float32)
    residual = broad - very_broad
    residual = np.clip(residual, -6.0, 4.0)
    fine = arr - broad
    fine = np.clip(fine, -5.0, 5.0)
    return np.clip(very_broad + 0.42 * residual + 0.72 * fine, 0.0, 255.0)


def odd_kernel_size(value: int) -> int:
    return max(1, int(value) | 1)


def sliding_positions(length: int, window: int, stride: int) -> list[int]:
    if length <= window:
        return [0]
    stride = max(1, int(stride))
    starts: list[int] = []
    cursor = 0
    while True:
        end = min(cursor + window, length)
        start = max(0, end - window)
        if not starts or start != starts[-1]:
            starts.append(start)
        if end >= length:
            break
        cursor += stride
    return starts


def iter_sliding_windows(
    width: int,
    height: int,
    window_w: int,
    window_h: int,
    stride_w: int,
    stride_h: int,
) -> Iterable[tuple[int, int, int, int]]:
    for y0 in sliding_positions(height, window_h, stride_h):
        for x0 in sliding_positions(width, window_w, stride_w):
            yield x0, y0, x0 + window_w, y0 + window_h


def fill_binary_holes(binary: np.ndarray) -> np.ndarray:
    binary_u8 = (binary > 0).astype(np.uint8)
    if binary_u8.sum() == 0:
        return binary_u8
    contours, _ = cv2.findContours(binary_u8.copy(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return binary_u8
    filled = np.zeros_like(binary_u8)
    for idx in range(len(contours)):
        cv2.drawContours(filled, contours, idx, 1, thickness=-1)
    return filled


def template_shape_metrics(mask: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    binary = (mask > 0).astype(np.uint8)
    filled = fill_binary_holes(binary)
    filled_area = int(filled.sum())
    if filled_area == 0:
        return filled, 1.0, 0.0, 0.0

    hole_ratio = max(0.0, (filled_area - int(binary.sum())) / filled_area)
    distance = cv2.distanceTransform(filled, cv2.DIST_L2, 5).astype(np.float32)
    if distance.max() <= 1.0:
        core = filled.astype(bool)
    else:
        core = distance >= max(1.0, 0.42 * float(distance.max()))
    core_fill_ratio = float(binary[core].mean()) if np.any(core) else 1.0

    masked = delta[filled > 0]
    if masked.size == 0 or not np.any(core):
        core_dark_ratio = 1.0
    else:
        core_mean = float(delta[core].mean())
        overall_mean = float(masked.mean())
        core_dark_ratio = core_mean / max(overall_mean, 1e-3)
    return filled, hole_ratio, core_fill_ratio, core_dark_ratio


def estimate_particle_candidates(
    gray: np.ndarray,
    background_sigma: float,
    deviation_sigma: float,
    dark_threshold: float,
    support_threshold: float,
    core_score: float,
    support_score: float,
    min_area: int,
    max_area: int,
) -> tuple[np.ndarray, np.ndarray]:
    bg = smooth(gray, background_sigma).astype(np.float32)
    dark = np.maximum(0.0, bg - gray.astype(np.float32))
    dev = smooth(np.abs(gray.astype(np.float32) - bg), deviation_sigma).astype(np.float32) + 1.0
    score = dark / dev

    core = ((dark >= dark_threshold) & (score >= core_score)).astype(np.uint8)
    support = ((dark >= support_threshold) & (score >= support_score)).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, kernel, iterations=1)
    support = cv2.morphologyEx(support, cv2.MORPH_OPEN, kernel, iterations=1)
    support = cv2.morphologyEx(support, cv2.MORPH_CLOSE, kernel, iterations=1)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(support, connectivity=8)
    accepted = np.zeros_like(support, dtype=np.uint8)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        component = labels == label
        if np.any(core & component):
            accepted[component] = 1

    accepted = cv2.morphologyEx(accepted, cv2.MORPH_OPEN, kernel, iterations=1)
    accepted = cv2.morphologyEx(accepted, cv2.MORPH_CLOSE, kernel, iterations=1)
    bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)
    return accepted, bg_u8


def bounding_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def summarize_series(values: list[float]) -> dict[str, float | int | list[float]]:
    if not values:
        return {"count": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0, "q10": 0.0, "q90": 0.0}
    arr = np.asarray(values, dtype=np.float32)
    return {
        "count": int(arr.size),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "q10": float(np.quantile(arr, 0.10)),
        "q90": float(np.quantile(arr, 0.90)),
    }


def blur_proxy_from_area_sharpness(area_px: float, sharpness: float) -> float:
    eq_diameter = equivalent_diameter(area_px)
    return float(eq_diameter / (math.sqrt(max(sharpness, 1e-6)) + 1e-3))


def estimate_components_for_stats(
    gray: np.ndarray,
    background_sigma: float,
    deviation_sigma: float,
    dark_threshold: float,
    support_threshold: float,
    core_score: float,
    support_score: float,
    min_area: int,
    max_area: int,
) -> tuple[list[dict], int]:
    accepted, bg = estimate_particle_candidates(
        gray=gray,
        background_sigma=background_sigma,
        deviation_sigma=deviation_sigma,
        dark_threshold=dark_threshold,
        support_threshold=support_threshold,
        core_score=core_score,
        support_score=support_score,
        min_area=min_area,
        max_area=max_area,
    )
    residual = np.maximum(0.0, bg.astype(np.float32) - gray.astype(np.float32))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(accepted, connectivity=8)
    components: list[dict] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        if area < min_area or area > max_area:
            continue
        component_mask = (labels[y : y + h, x : x + w] == label).astype(np.uint8)
        if component_mask.sum() == 0:
            continue
        local_delta = residual[y : y + h, x : x + w]
        mean_delta = float(local_delta[component_mask > 0].mean())
        lap = cv2.Laplacian(gray[y : y + h, x : x + w], cv2.CV_32F)
        sharpness = float(np.var(lap[component_mask > 0])) if np.any(component_mask > 0) else 0.0
        components.append(
            {
                "area_px": area,
                "equivalent_diameter_px": equivalent_diameter(area),
                "mean_delta": mean_delta,
                "sharpness": sharpness,
                "blur_proxy": blur_proxy_from_area_sharpness(area, sharpness),
            }
        )
    return components, int(accepted.sum())


def extract_particle_bank(args: argparse.Namespace) -> None:
    groups = group_images_by_sample(args.dataset_root)
    if not groups:
        raise SystemExit(f"No sample folders found under {args.dataset_root}")
    if args.sample_id:
        if args.sample_id not in groups:
            raise SystemExit(f"Sample {args.sample_id} not found under {args.dataset_root}")
        groups = {args.sample_id: groups[args.sample_id]}

    rng = random.Random(args.seed)
    bank_dir = args.output_dir
    (bank_dir / "delta").mkdir(parents=True, exist_ok=True)
    (bank_dir / "mask").mkdir(parents=True, exist_ok=True)

    entries: list[dict] = []
    per_sample_counts: dict[str, int] = {}
    global_index = 0

    def process_bank_image(sample_id: str, image_path: Path) -> tuple[Path, list[dict]]:
        gray = load_gray(image_path)
        accepted, bg = estimate_particle_candidates(
            gray=gray,
            background_sigma=args.background_sigma,
            deviation_sigma=args.deviation_sigma,
            dark_threshold=args.dark_threshold,
            support_threshold=args.support_threshold,
            core_score=args.core_score,
            support_score=args.support_score,
            min_area=args.min_area,
            max_area=args.max_area,
        )

        count, labels, stats, _ = cv2.connectedComponentsWithStats(accepted, connectivity=8)
        residual = np.maximum(0.0, bg.astype(np.float32) - gray.astype(np.float32))
        candidates: list[dict] = []
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])

            if w > args.max_width or h > args.max_height:
                continue

            x0 = max(0, x - args.crop_margin)
            y0 = max(0, y - args.crop_margin)
            x1 = min(gray.shape[1], x + w + args.crop_margin)
            y1 = min(gray.shape[0], y + h + args.crop_margin)

            iso_x0 = max(0, x - args.isolation_margin)
            iso_y0 = max(0, y - args.isolation_margin)
            iso_x1 = min(gray.shape[1], x + w + args.isolation_margin)
            iso_y1 = min(gray.shape[0], y + h + args.isolation_margin)
            iso_labels = labels[iso_y0:iso_y1, iso_x0:iso_x1]
            unique_labels = set(int(v) for v in np.unique(iso_labels) if int(v) != 0)
            if unique_labels != {label}:
                continue

            component_mask = (labels[y0:y1, x0:x1] == label).astype(np.uint8)
            if component_mask.sum() == 0:
                continue

            delta_crop = residual[y0:y1, x0:x1]
            filled_mask, hole_ratio, core_fill_ratio, core_dark_ratio = template_shape_metrics(component_mask, delta_crop)
            if hole_ratio > args.max_hole_ratio:
                continue
            if core_fill_ratio < args.min_core_fill_ratio:
                continue
            if core_dark_ratio < args.min_core_dark_ratio:
                continue

            component_mask = filled_mask
            area = int(component_mask.sum())
            delta_crop = delta_crop * component_mask
            mean_delta = float(delta_crop[component_mask > 0].mean())
            if mean_delta < 4.0:
                continue

            lap = cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_32F)
            sharpness = float(np.var(lap[component_mask > 0])) if np.any(component_mask > 0) else 0.0
            if sharpness < args.min_sharpness:
                continue

            delta_crop = densify_particle_delta(
                delta_crop,
                component_mask.astype(np.float32),
                eq_diameter_px=equivalent_diameter(area),
                fill_strength=0.82,
            )

            score = math.sqrt(max(area, 1)) * mean_delta * (1.0 + min(sharpness, 50.0) / 80.0)
            score *= max(0.25, 1.0 - 0.9 * hole_ratio) * (0.7 + 0.3 * core_fill_ratio) * (0.7 + 0.3 * core_dark_ratio)
            candidates.append(
                {
                    "area": area,
                    "equivalent_diameter_px": equivalent_diameter(area),
                    "mask": component_mask * 255,
                    "delta": np.clip(delta_crop, 0, 255),
                    "width": x1 - x0,
                    "height": y1 - y0,
                    "mean_delta": mean_delta,
                    "sharpness": sharpness,
                    "hole_ratio": hole_ratio,
                    "core_fill_ratio": core_fill_ratio,
                    "core_dark_ratio": core_dark_ratio,
                    "score": score,
                }
            )
        candidates.sort(key=lambda item: item["score"], reverse=True)
        if args.keep_per_image > 0:
            candidates = select_diverse_candidates(candidates, args.keep_per_image)
        return image_path, candidates

    for sample_id, image_paths in groups.items():
        pool = list(image_paths)
        rng.shuffle(pool)
        if args.max_images_per_sample > 0:
            pool = pool[: args.max_images_per_sample]

        sample_saved = 0
        completed = 0
        if args.num_workers > 1:
            with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
                futures = [executor.submit(process_bank_image, sample_id, image_path) for image_path in pool]
                for future in as_completed(futures):
                    image_path, candidates = future.result()
                    for item in candidates:
                        item_id = f"{sample_id.replace('#', 's')}_{global_index:06d}"
                        delta_path = bank_dir / "delta" / f"{item_id}.png"
                        mask_path = bank_dir / "mask" / f"{item_id}.png"
                        save_u8(delta_path, item["delta"])
                        save_u8(mask_path, item["mask"])
                        entries.append(
                            {
                                "id": item_id,
                                "sample_id": sample_id,
                                "source_image": str(image_path),
                                "area": item["area"],
                                "width": item["width"],
                                "height": item["height"],
                                "mean_delta": item["mean_delta"],
                                "sharpness": item["sharpness"],
                                "hole_ratio": item["hole_ratio"],
                                "core_fill_ratio": item["core_fill_ratio"],
                                "core_dark_ratio": item["core_dark_ratio"],
                                "score": item["score"],
                                "delta_path": str(delta_path),
                                "mask_path": str(mask_path),
                            }
                        )
                        global_index += 1
                        sample_saved += 1
                    completed += 1
                    if completed % 10 == 0 or completed == len(pool):
                        print(f"[build-bank] {sample_id}: processed {completed}/{len(pool)} images, saved {sample_saved}")
        else:
            for image_index, image_path in enumerate(pool, start=1):
                _, candidates = process_bank_image(sample_id, image_path)
                for item in candidates:
                    item_id = f"{sample_id.replace('#', 's')}_{global_index:06d}"
                    delta_path = bank_dir / "delta" / f"{item_id}.png"
                    mask_path = bank_dir / "mask" / f"{item_id}.png"
                    save_u8(delta_path, item["delta"])
                    save_u8(mask_path, item["mask"])
                    entries.append(
                        {
                            "id": item_id,
                            "sample_id": sample_id,
                            "source_image": str(image_path),
                            "area": item["area"],
                            "width": item["width"],
                                "height": item["height"],
                                "mean_delta": item["mean_delta"],
                                "sharpness": item["sharpness"],
                                "hole_ratio": item["hole_ratio"],
                                "core_fill_ratio": item["core_fill_ratio"],
                                "core_dark_ratio": item["core_dark_ratio"],
                                "score": item["score"],
                                "delta_path": str(delta_path),
                                "mask_path": str(mask_path),
                            }
                        )
                    global_index += 1
                    sample_saved += 1
                if image_index % 10 == 0 or image_index == len(pool):
                    print(f"[build-bank] {sample_id}: processed {image_index}/{len(pool)} images, saved {sample_saved}")

        per_sample_counts[sample_id] = sample_saved

    if not entries:
        raise SystemExit("Particle bank is empty. Relax thresholds or increase source images.")

    write_json(
        bank_dir / "metadata.json",
        {
            "dataset_root": str(args.dataset_root),
            "particle_count": len(entries),
            "per_sample_counts": per_sample_counts,
            "parameters": {
                "seed": args.seed,
                "sample_id": args.sample_id,
                "max_images_per_sample": args.max_images_per_sample,
                "keep_per_image": args.keep_per_image,
                "background_sigma": args.background_sigma,
                "deviation_sigma": args.deviation_sigma,
                "dark_threshold": args.dark_threshold,
                "support_threshold": args.support_threshold,
                "core_score": args.core_score,
                "support_score": args.support_score,
                "min_area": args.min_area,
                "max_area": args.max_area,
                "max_width": args.max_width,
                "max_height": args.max_height,
                "crop_margin": args.crop_margin,
                "isolation_margin": args.isolation_margin,
                "min_sharpness": args.min_sharpness,
                "max_hole_ratio": args.max_hole_ratio,
                "min_core_fill_ratio": args.min_core_fill_ratio,
                "min_core_dark_ratio": args.min_core_dark_ratio,
            },
            "entries": entries,
        },
    )
    print(f"[build-bank] done: saved {len(entries)} templates to {bank_dir}")


def analyze_real_stats(args: argparse.Namespace) -> None:
    groups = group_images_by_sample(args.dataset_root)
    if not groups:
        raise SystemExit(f"No sample folders found under {args.dataset_root}")
    if args.sample_id:
        if args.sample_id not in groups:
            raise SystemExit(f"Sample {args.sample_id} not found under {args.dataset_root}")
        groups = {args.sample_id: groups[args.sample_id]}

    rng = random.Random(args.seed)
    parameters = {}
    for key, value in vars(args).items():
        parameters[key] = str(value) if isinstance(value, Path) else value
    output: dict[str, dict] = {"dataset_root": str(args.dataset_root), "samples": {}, "parameters": parameters}

    def process_stats_image(image_path: Path) -> tuple[list[dict], int]:
        gray = load_gray(image_path)
        return estimate_components_for_stats(
            gray=gray,
            background_sigma=args.background_sigma,
            deviation_sigma=args.deviation_sigma,
            dark_threshold=args.dark_threshold,
            support_threshold=args.support_threshold,
            core_score=args.core_score,
            support_score=args.support_score,
            min_area=args.min_area,
            max_area=args.max_area,
        )

    for sample_id, image_paths in groups.items():
        pool = list(image_paths)
        rng.shuffle(pool)
        if args.max_images_per_sample > 0:
            pool = pool[: args.max_images_per_sample]
        if not pool:
            continue

        image_particle_counts: list[int] = []
        image_foreground_fraction: list[float] = []
        eq_diameters: list[float] = []
        mean_deltas: list[float] = []
        sharpness_values: list[float] = []
        blur_proxies: list[float] = []
        image_area = 0

        sample_image_area = int(load_gray(pool[0]).shape[0] * load_gray(pool[0]).shape[1])
        image_area = sample_image_area
        if args.num_workers > 1:
            with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
                futures = [executor.submit(process_stats_image, image_path) for image_path in pool]
                for index, future in enumerate(as_completed(futures), start=1):
                    components, mask_sum = future.result()
                    image_particle_counts.append(len(components))
                    image_foreground_fraction.append(mask_sum / max(image_area, 1))
                    for component in components:
                        eq_diameters.append(float(component["equivalent_diameter_px"]))
                        mean_deltas.append(float(component["mean_delta"]))
                        sharpness_values.append(float(component["sharpness"]))
                        blur_proxies.append(float(component["blur_proxy"]))
                    if index % 10 == 0 or index == len(pool):
                        print(f"[analyze-real-stats] {sample_id}: processed {index}/{len(pool)} images")
        else:
            for index, image_path in enumerate(pool, start=1):
                gray = load_gray(image_path)
                image_area = int(gray.shape[0] * gray.shape[1])
                components, mask_sum = estimate_components_for_stats(
                    gray=gray,
                    background_sigma=args.background_sigma,
                    deviation_sigma=args.deviation_sigma,
                    dark_threshold=args.dark_threshold,
                    support_threshold=args.support_threshold,
                    core_score=args.core_score,
                    support_score=args.support_score,
                    min_area=args.min_area,
                    max_area=args.max_area,
                )
                image_particle_counts.append(len(components))
                image_foreground_fraction.append(mask_sum / max(image_area, 1))
                for component in components:
                    eq_diameters.append(float(component["equivalent_diameter_px"]))
                    mean_deltas.append(float(component["mean_delta"]))
                    sharpness_values.append(float(component["sharpness"]))
                    blur_proxies.append(float(component["blur_proxy"]))
                if index % 10 == 0 or index == len(pool):
                    print(f"[analyze-real-stats] {sample_id}: processed {index}/{len(pool)} images")

        output["samples"][sample_id] = {
            "image_count": len(pool),
            "image_area": image_area,
            "image_particle_counts": image_particle_counts,
            "image_foreground_fraction": image_foreground_fraction,
            "eq_diameter_px": eq_diameters,
            "mean_delta": mean_deltas,
            "sharpness": sharpness_values,
            "blur_proxy": blur_proxies,
            "summaries": {
                "image_particle_counts": summarize_series([float(v) for v in image_particle_counts]),
                "image_foreground_fraction": summarize_series(image_foreground_fraction),
                "eq_diameter_px": summarize_series(eq_diameters),
                "mean_delta": summarize_series(mean_deltas),
                "sharpness": summarize_series(sharpness_values),
                "blur_proxy": summarize_series(blur_proxies),
            },
        }
        print(
            f"[analyze-real-stats] {sample_id}: count median {np.median(image_particle_counts):.1f}, "
            f"diameter median {np.median(eq_diameters) if eq_diameters else 0.0:.2f}"
        )

    write_json(args.output_path, output)
    print(f"[analyze-real-stats] done: wrote statistics to {args.output_path}")


def estimate_background_obstruction_mask(gray: np.ndarray) -> np.ndarray:
    mask, _ = estimate_particle_candidates(gray=gray, **BACKGROUND_MASK_CONFIG)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=1)
    return mask.astype(np.uint8)


def clean_background_crop(
    crop: np.ndarray,
    *,
    detail_strength: float,
    smooth_sigma: float,
    inpaint_radius: int,
    mask_dilate: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    obstruction_mask = estimate_background_obstruction_mask(crop.astype(np.uint8))
    if mask_dilate > 0:
        kernel_size = odd_kernel_size(mask_dilate)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        obstruction_mask = cv2.dilate(obstruction_mask, kernel, iterations=1)

    coverage = float(obstruction_mask.mean())
    source_u8 = np.clip(crop, 0.0, 255.0).astype(np.uint8)
    if obstruction_mask.sum() > 0:
        inpainted = cv2.inpaint(source_u8, obstruction_mask * 255, max(1, int(inpaint_radius)), cv2.INPAINT_TELEA).astype(np.float32)
    else:
        inpainted = source_u8.astype(np.float32)

    broad = smooth(inpainted, max(1.0, smooth_sigma)).astype(np.float32)
    fine = inpainted - smooth(inpainted, max(0.85, smooth_sigma / 2.6)).astype(np.float32)
    fine = np.clip(fine, -4.8, 4.8)
    cleaned = np.clip(0.84 * inpainted + 0.16 * broad + detail_strength * fine, 0.0, 255.0)
    return cleaned, obstruction_mask, coverage


def build_background_bank(args: argparse.Namespace) -> None:
    groups = group_images_by_sample(args.dataset_root)
    if not groups:
        raise SystemExit(f"No sample folders found under {args.dataset_root}")
    if args.sample_id:
        if args.sample_id not in groups:
            raise SystemExit(f"Sample {args.sample_id} not found under {args.dataset_root}")
        groups = {args.sample_id: groups[args.sample_id]}

    rng = random.Random(args.seed)
    out_dir = args.output_dir
    patch_dir = out_dir / "patches"
    mask_dir = out_dir / "debug_masks"
    patch_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    patch_w, patch_h = int(args.patch_size[0]), int(args.patch_size[1])
    stride_w, stride_h = int(args.stride[0]), int(args.stride[1])
    entries: list[dict] = []
    per_sample_counts: dict[str, int] = {}
    global_index = 0

    for sample_id, image_paths in groups.items():
        pool = list(image_paths)
        rng.shuffle(pool)
        if args.max_images_per_sample > 0:
            pool = pool[: args.max_images_per_sample]

        sample_saved = 0
        for image_index, image_path in enumerate(pool, start=1):
            gray = load_gray(image_path)
            h, w = gray.shape
            if w < patch_w or h < patch_h:
                scale = max(patch_w / max(w, 1), patch_h / max(h, 1))
                new_w = int(math.ceil(w * scale))
                new_h = int(math.ceil(h * scale))
                gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                h, w = gray.shape

            candidates: list[dict] = []
            for x0, y0, x1, y1 in iter_sliding_windows(w, h, patch_w, patch_h, stride_w, stride_h):
                crop = gray[y0:y1, x0:x1].astype(np.float32)
                cleaned, debug_mask, coverage = clean_background_crop(
                    crop,
                    detail_strength=float(args.detail_strength),
                    smooth_sigma=float(args.smooth_sigma),
                    inpaint_radius=int(args.inpaint_radius),
                    mask_dilate=int(args.mask_dilate),
                )
                if coverage > args.max_foreground_fraction:
                    continue
                candidates.append(
                    {
                        "x0": x0,
                        "y0": y0,
                        "coverage": coverage,
                        "cleaned": cleaned,
                        "debug_mask": debug_mask,
                        "mean_intensity": float(cleaned.mean()),
                        "std_intensity": float(cleaned.std()),
                    }
                )

            candidates.sort(key=lambda item: (item["coverage"], -item["std_intensity"]))
            if args.keep_per_image > 0:
                candidates = candidates[: args.keep_per_image]

            for item in candidates:
                patch_id = f"{sample_id.replace('#', 's')}_{global_index:06d}"
                patch_path = patch_dir / f"{patch_id}.png"
                debug_mask_path = mask_dir / f"{patch_id}.png"
                save_u8(patch_path, item["cleaned"])
                save_u8(debug_mask_path, item["debug_mask"] * 255)
                entries.append(
                    {
                        "id": patch_id,
                        "sample_id": sample_id,
                        "source_image": str(image_path),
                        "patch_path": str(patch_path),
                        "debug_mask_path": str(debug_mask_path),
                        "x0": item["x0"],
                        "y0": item["y0"],
                        "width": patch_w,
                        "height": patch_h,
                        "foreground_fraction": item["coverage"],
                        "mean_intensity": item["mean_intensity"],
                        "std_intensity": item["std_intensity"],
                    }
                )
                global_index += 1
                sample_saved += 1

            if image_index % 10 == 0 or image_index == len(pool):
                print(
                    f"[build-background-bank] {sample_id}: processed {image_index}/{len(pool)} images, "
                    f"saved {sample_saved} patches"
                )

        per_sample_counts[sample_id] = sample_saved

    if not entries:
        raise SystemExit("Background bank is empty. Relax coverage threshold or increase source images.")

    write_json(
        out_dir / "metadata.json",
        {
            "dataset_root": str(args.dataset_root),
            "patch_count": len(entries),
            "per_sample_counts": per_sample_counts,
            "parameters": {
                "seed": args.seed,
                "sample_id": args.sample_id,
                "max_images_per_sample": args.max_images_per_sample,
                "patch_size": list(args.patch_size),
                "stride": list(args.stride),
                "keep_per_image": args.keep_per_image,
                "max_foreground_fraction": args.max_foreground_fraction,
                "detail_strength": args.detail_strength,
                "smooth_sigma": args.smooth_sigma,
                "inpaint_radius": args.inpaint_radius,
                "mask_dilate": args.mask_dilate,
                "background_mask_config": BACKGROUND_MASK_CONFIG,
            },
            "entries": entries,
        },
    )
    print(f"[build-background-bank] done: saved {len(entries)} cleaned patches to {out_dir}")


def load_bank(bank_dir: Path) -> list[ParticleEntry]:
    metadata_path = bank_dir / "metadata.json"
    if not metadata_path.exists():
        raise SystemExit(f"Missing bank metadata: {metadata_path}")
    payload = json.loads(metadata_path.read_text())

    def resolve_bank_asset(path_like: str, subdir: str) -> Path:
        path = Path(path_like)
        if path.exists():
            return path
        candidate = bank_dir / subdir / path.name
        return candidate

    items = [
        ParticleEntry(
            sample_id=item["sample_id"],
            delta_path=resolve_bank_asset(item["delta_path"], "delta"),
            mask_path=resolve_bank_asset(item["mask_path"], "mask"),
            area=int(item["area"]),
            width=int(item["width"]),
            height=int(item["height"]),
            mean_delta=float(item["mean_delta"]),
            sharpness=float(item["sharpness"]),
            score=float(item["score"]),
        )
        for item in payload["entries"]
    ]
    if not items:
        raise SystemExit(f"Particle bank is empty: {metadata_path}")
    return items


def load_background_bank(bank_dir: Path | None) -> dict[str, list[BackgroundPatchEntry]]:
    if bank_dir is None:
        return {}
    metadata_path = bank_dir / "metadata.json"
    if not metadata_path.exists():
        raise SystemExit(f"Missing background bank metadata: {metadata_path}")
    payload = json.loads(metadata_path.read_text())
    grouped: dict[str, list[BackgroundPatchEntry]] = {}

    def resolve_patch_asset(path_like: str, subdir: str) -> Path:
        path = Path(path_like)
        if path.exists():
            return path
        return bank_dir / subdir / path.name

    for item in payload.get("entries", []):
        entry = BackgroundPatchEntry(
            sample_id=item["sample_id"],
            patch_path=resolve_patch_asset(item["patch_path"], "patches"),
            source_image=Path(item["source_image"]),
            foreground_fraction=float(item["foreground_fraction"]),
            mean_intensity=float(item["mean_intensity"]),
            std_intensity=float(item["std_intensity"]),
        )
        grouped.setdefault(entry.sample_id, []).append(entry)
    return grouped


def load_real_stats(path: Path | None) -> dict | None:
    if path is None:
        return None
    if not path.exists():
        raise SystemExit(f"Missing stats file: {path}")
    return json.loads(path.read_text())


def choose_background_patch(
    image_path: Path,
    canvas_w: int,
    canvas_h: int,
    sigma: float,
    detail_strength: float,
    close_kernel: int,
    smooth_sigma: float,
    candidate_tries: int,
    inpaint_radius: int,
    mask_dilate: int,
    target_mean: float,
    target_std: float,
    camera_texture: bool,
    args: argparse.Namespace,
    rng: random.Random,
) -> tuple[np.ndarray, str, float]:
    gray = load_gray(image_path)
    h, w = gray.shape
    if w < canvas_w or h < canvas_h:
        scale = max(canvas_w / w, canvas_h / h)
        new_w = int(math.ceil(w * scale))
        new_h = int(math.ceil(h * scale))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        h, w = gray.shape

    kernel_size = max(3, int(close_kernel) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    best_patch: np.ndarray | None = None
    best_source = str(image_path)
    best_coverage = float("inf")
    tries = max(1, int(candidate_tries))

    for _ in range(tries):
        x = rng.randint(0, w - canvas_w)
        y = rng.randint(0, h - canvas_h)
        crop = gray[y : y + canvas_h, x : x + canvas_w].astype(np.float32)
        closed = cv2.morphologyEx(crop, cv2.MORPH_CLOSE, kernel)
        cleaned, _, coverage = clean_background_crop(
            closed,
            detail_strength=detail_strength,
            smooth_sigma=max(1.0, smooth_sigma),
            inpaint_radius=inpaint_radius,
            mask_dilate=mask_dilate,
        )
        broad = smooth(cleaned, max(1.0, smooth_sigma)).astype(np.float32)
        detail = cleaned - smooth(cleaned, max(1.0, sigma / 2.8)).astype(np.float32)
        detail = np.clip(detail, -4.5, 4.5)
        patch = np.clip(0.90 * cleaned + 0.10 * broad + detail_strength * detail, 0.0, 255.0)
        if getattr(args, "background_tone_mode", "fixed") == "source":
            # Keep source brightness while retaining the particle-cleaning operations above.
            patch = patch + (float(crop.mean()) - float(patch.mean()))
        else:
            patch = normalize_to_target(patch, target_mean=target_mean, target_std=target_std)
        if camera_texture:
            patch = add_camera_texture(patch, args=args, rng=rng)
        patch = harmonize_background(patch)
        if coverage < best_coverage:
            best_patch = patch
            best_source = f"{image_path}:{x},{y}"
            best_coverage = coverage

    if best_patch is None:
        raise SystemExit(f"Failed to choose background patch from {image_path}")
    return best_patch, best_source, best_coverage


def choose_background_from_bank(
    entries: list[BackgroundPatchEntry],
    canvas_w: int,
    canvas_h: int,
    target_mean: float,
    target_std: float,
    camera_texture: bool,
    args: argparse.Namespace,
    rng: random.Random,
) -> tuple[np.ndarray, str, float]:
    if not entries:
        raise SystemExit("Background bank is empty for the requested sample.")
    weights = []
    for entry in entries:
        texture_term = max(entry.std_intensity, 1.0) / 24.0
        weights.append((1.0 / max(entry.foreground_fraction + 0.004, 0.004)) * texture_term)
    chosen = rng.choices(entries, weights=weights, k=1)[0]
    patch = load_gray(chosen.patch_path).astype(np.float32)
    if patch.shape[1] != canvas_w or patch.shape[0] != canvas_h:
        patch = cv2.resize(patch, (canvas_w, canvas_h), interpolation=cv2.INTER_CUBIC)
    patch = normalize_to_target(patch, target_mean=target_mean, target_std=target_std)
    if camera_texture:
        patch = add_camera_texture(patch, args=args, rng=rng)
    patch = harmonize_background(patch)
    return patch, str(chosen.patch_path), chosen.foreground_fraction


def weighted_choice(rng: random.Random, items: list[ParticleEntry], count: int) -> Iterable[ParticleEntry]:
    weights = []
    for item in items:
        eq = equivalent_diameter(item.area)
        quality = 1.0 + min(item.sharpness, 60.0) / 50.0
        size_penalty = max(eq, 6.0) ** 0.45
        darkness_penalty = max(item.mean_delta, 4.0) ** 0.18
        weights.append(quality / (size_penalty * darkness_penalty))
    indices = rng.choices(range(len(items)), weights=weights, k=count)
    for idx in indices:
        yield items[idx]


def load_particle_arrays(entry: ParticleEntry) -> tuple[np.ndarray, np.ndarray]:
    delta = load_gray(entry.delta_path).astype(np.float32)
    mask = (load_gray(entry.mask_path) > 0).astype(np.float32)
    return delta, mask


def transform_particle(
    delta: np.ndarray,
    mask: np.ndarray,
    scale: float,
    angle_deg: float,
    flip_horizontal: bool,
    darkness_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    if flip_horizontal:
        delta = np.ascontiguousarray(np.fliplr(delta))
        mask = np.ascontiguousarray(np.fliplr(mask))

    new_w = max(3, int(round(delta.shape[1] * scale)))
    new_h = max(3, int(round(delta.shape[0] * scale)))
    delta = cv2.resize(delta, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    center = (new_w / 2.0, new_h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    bound_w = int(new_h * sin + new_w * cos)
    bound_h = int(new_h * cos + new_w * sin)
    matrix[0, 2] += bound_w / 2.0 - center[0]
    matrix[1, 2] += bound_h / 2.0 - center[1]

    delta = cv2.warpAffine(delta, matrix, (bound_w, bound_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cv2.warpAffine(mask, matrix, (bound_w, bound_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = np.clip(mask, 0.0, 1.0)
    delta = np.clip(delta * darkness_scale, 0.0, 255.0)
    return delta, mask


def disk_kernel(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    support = (x * x + y * y) <= radius * radius
    kernel = support.astype(np.float32)
    kernel /= max(kernel.sum(), 1.0)
    return kernel


def apply_disk_psf(image: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 1:
        return image.copy()
    return cv2.filter2D(image, -1, disk_kernel(radius), borderType=cv2.BORDER_REPLICATE)


def densify_particle_delta(
    delta: np.ndarray,
    mask: np.ndarray,
    eq_diameter_px: float,
    fill_strength: float,
) -> np.ndarray:
    binary = (mask >= 0.5).astype(np.uint8)
    if binary.sum() == 0:
        return delta
    masked = delta[binary > 0]
    q35 = float(np.quantile(masked, 0.35))
    q90 = float(np.quantile(masked, 0.90))
    peak = max(q90, q35 + 1.0)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5).astype(np.float32)
    if distance.max() <= 1e-6:
        return delta
    distance /= distance.max()
    gamma = float(np.interp(eq_diameter_px, [4.0, 18.0, 48.0], [0.32, 0.52, 0.85]))
    core_field = (q35 + (peak - q35) * np.power(distance, gamma)) * binary.astype(np.float32)
    dense = np.maximum(delta, fill_strength * core_field + (1.0 - fill_strength) * delta)
    texture = np.ones_like(dense, dtype=np.float32)
    texture[binary > 0] = np.clip(delta[binary > 0] / max(peak, 1.0), 0.72, 1.18)
    return np.clip(dense * texture * binary + dense * (1.0 - binary), 0.0, 255.0)


def classify_particle_scale(eq_diameter_px: float) -> str:
    if eq_diameter_px < 11.0:
        return "small"
    if eq_diameter_px < 22.0:
        return "medium"
    return "large"


def select_diverse_candidates(candidates: list[dict], keep_per_image: int) -> list[dict]:
    if keep_per_image <= 0 or len(candidates) <= keep_per_image:
        return candidates

    buckets = {
        "small": [],
        "medium": [],
        "large": [],
    }
    for item in candidates:
        buckets[classify_particle_scale(float(item["equivalent_diameter_px"]))].append(item)

    quotas = {
        "small": max(1, int(round(keep_per_image * 0.55))),
        "medium": max(1, int(round(keep_per_image * 0.30))),
        "large": max(1, keep_per_image - int(round(keep_per_image * 0.55)) - int(round(keep_per_image * 0.30))),
    }

    selected: list[dict] = []
    for key in ("small", "medium", "large"):
        selected.extend(buckets[key][: quotas[key]])

    if len(selected) < keep_per_image:
        chosen_ids = {id(item) for item in selected}
        leftovers = [item for item in candidates if id(item) not in chosen_ids]
        selected.extend(leftovers[: keep_per_image - len(selected)])

    selected.sort(key=lambda item: item["score"], reverse=True)
    return selected[:keep_per_image]


def create_procedural_small_mask(eq_diameter_px: float, rng: random.Random) -> tuple[np.ndarray, str]:
    radius = max(2, int(round(0.5 * eq_diameter_px * rng.uniform(0.80, 1.10))))
    size = max(16, radius * 6)
    mask = np.zeros((size, size), dtype=np.uint8)
    cx = size // 2
    cy = size // 2

    if eq_diameter_px < 7.0:
        shape_mode = "dot"
    elif eq_diameter_px < 10.5:
        shape_mode = rng.choices(["dot", "ellipse", "chip"], weights=[0.45, 0.35, 0.20], k=1)[0]
    else:
        shape_mode = rng.choices(["ellipse", "chip"], weights=[0.55, 0.45], k=1)[0]

    if shape_mode == "dot":
        rr = max(1, int(round(radius * rng.uniform(0.85, 1.20))))
        cv2.circle(mask, (cx, cy), rr, 1, -1)
    elif shape_mode == "ellipse":
        axes = (
            max(1, int(round(radius * rng.uniform(0.90, 1.35)))),
            max(1, int(round(radius * rng.uniform(0.65, 1.05)))),
        )
        angle = float(rng.uniform(0.0, 180.0))
        cv2.ellipse(mask, (cx, cy), axes, angle, 0, 360, 1, -1)
    else:
        pts = []
        n = rng.randint(6, 10)
        angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        for a in angles:
            rr = radius * rng.uniform(0.70, 1.25)
            pts.append([int(cx + rr * math.cos(a)), int(cy + rr * math.sin(a))])
        cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 1)
        if rng.random() < 0.45:
            tiny_r = max(1, radius // 2)
            off = int(radius * rng.uniform(0.50, 1.00))
            cv2.circle(mask, (cx + off, cy), tiny_r, 1, -1)
    return mask.astype(np.float32), shape_mode


def build_procedural_small_particle(
    target_eq: float,
    target_mean_delta: float,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray, dict]:
    mask, shape_mode = create_procedural_small_mask(target_eq, rng)
    binary = fill_binary_holes(mask >= 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5).astype(np.float32)
    if dist.max() <= 1e-6:
        delta = binary.astype(np.float32) * target_mean_delta
        return delta, binary.astype(np.float32), {"shape_mode": shape_mode, "source_type": "procedural-small"}

    dist /= dist.max()
    peak = float(target_mean_delta) * rng.uniform(1.90, 2.85)

    if shape_mode == "dot":
        gamma = rng.uniform(0.22, 0.40)
        field = np.power(dist, gamma) * peak
        if rng.random() < 0.30:
            erosion = cv2.erode(binary, np.ones((3, 3), np.uint8), iterations=1).astype(np.float32)
            field = np.maximum(field, erosion * peak * rng.uniform(0.30, 0.48))
    elif shape_mode == "ellipse":
        gamma = rng.uniform(0.36, 0.66)
        field = np.power(dist, gamma) * peak
    else:
        smooth_dist = cv2.GaussianBlur(dist, (0, 0), rng.uniform(0.8, 1.6))
        if smooth_dist.max() > 1e-6:
            smooth_dist /= smooth_dist.max()
        field = np.power(smooth_dist, rng.uniform(0.60, 0.95)) * peak

    texture = np.clip(
        np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(1.0, 0.07, field.shape).astype(np.float32),
        0.72,
        1.25,
    )
    field = np.clip(field * texture * binary.astype(np.float32), 0.0, 255.0)
    field = np.maximum(field, binary.astype(np.float32) * target_mean_delta * rng.uniform(0.85, 1.10))
    return field, binary.astype(np.float32), {"shape_mode": shape_mode, "source_type": "procedural-small"}


def build_absorption_field(
    delta: np.ndarray,
    mask: np.ndarray,
    *,
    eq_diameter_px: float,
    sigma: float,
    absorption_blend: float,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    binary = fill_binary_holes(mask >= 0.35).astype(np.uint8)
    if binary.sum() == 0:
        return delta.copy(), mask.copy()

    masked = delta[binary > 0]
    if masked.size == 0:
        return delta.copy(), mask.copy()

    support = binary.astype(np.float32)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5).astype(np.float32)
    if dist.max() <= 1e-6:
        return np.clip(delta * support, 0.0, 255.0), support
    dist /= dist.max()

    peak = float(np.quantile(masked, 0.90))
    shoulder = float(np.quantile(masked, 0.35))
    pedestal = float(np.quantile(masked, 0.20))
    particle_scale = classify_particle_scale(eq_diameter_px)

    if particle_scale == "small":
        gamma = rng.uniform(0.24, 0.45)
        field = np.power(dist, gamma) * peak
        field *= rng.uniform(0.88, 1.05)
        if rng.random() < 0.35:
            erosion = cv2.erode(binary, np.ones((3, 3), np.uint8), iterations=1).astype(np.float32)
            field = np.maximum(field, erosion * peak * rng.uniform(0.35, 0.55))
    elif particle_scale == "medium":
        gamma = rng.uniform(0.55, 0.90)
        field = np.power(dist, gamma) * peak
        field = np.maximum(field, support * shoulder * 0.90)
    else:
        smooth_dist = cv2.GaussianBlur(dist, (0, 0), rng.uniform(1.6, 3.0))
        if smooth_dist.max() > 1e-6:
            smooth_dist /= smooth_dist.max()
        field = np.power(smooth_dist, rng.uniform(0.80, 1.25)) * peak
        field = np.maximum(field, support * shoulder)
        if sigma >= 3.0:
            halo = cv2.GaussianBlur(support, (0, 0), 1.4 + 0.30 * sigma)
            if halo.max() > 1e-6:
                halo /= halo.max()
            field = np.maximum(field, halo * peak * rng.uniform(0.12, 0.24))

    original = np.maximum(delta, support * pedestal)
    blend = float(np.clip(absorption_blend, 0.0, 1.0))
    texture = np.clip(
        np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(
            1.0,
            0.08 if particle_scale == "small" else 0.12,
            field.shape,
        ).astype(np.float32),
        0.65,
        1.35,
    )
    field = np.maximum((1.0 - blend) * original + blend * field, support * pedestal)
    field = field * texture * support
    return np.clip(field, 0.0, 255.0), support


def build_optical_support(
    true_mask: np.ndarray,
    blur_mask: np.ndarray,
    *,
    eq_diameter_px: float,
    sigma: float,
    rng: random.Random,
) -> np.ndarray:
    binary = fill_binary_holes(true_mask >= 0.35).astype(np.float32)
    if binary.sum() == 0:
        return np.clip(blur_mask, 0.0, 1.0)

    particle_scale = classify_particle_scale(eq_diameter_px)
    if particle_scale == "small":
        disk_radius = max(1, int(round(0.30 * sigma + 0.80)))
        support = apply_disk_psf(binary, disk_radius)
        support = cv2.GaussianBlur(
            support,
            (0, 0),
            sigmaX=max(0.28, 0.18 * sigma + 0.30),
            sigmaY=max(0.28, 0.18 * sigma + 0.30),
            borderType=cv2.BORDER_REPLICATE,
        )
        threshold = rng.uniform(0.20, 0.34)
        thresholded = (support > threshold).astype(np.float32)
        softened = cv2.GaussianBlur(
            thresholded,
            (0, 0),
            sigmaX=max(0.20, 0.10 * sigma + 0.20),
            sigmaY=max(0.20, 0.10 * sigma + 0.20),
            borderType=cv2.BORDER_REPLICATE,
        )
        return np.clip(0.60 * support + 0.40 * softened, 0.0, 1.0)

    if particle_scale == "medium":
        support = cv2.GaussianBlur(
            binary,
            (0, 0),
            sigmaX=max(0.24, 0.10 * sigma + 0.18),
            sigmaY=max(0.24, 0.10 * sigma + 0.18),
            borderType=cv2.BORDER_REPLICATE,
        )
        thresholded = (blur_mask > 0.18).astype(np.float32)
        return np.clip(0.48 * support + 0.32 * blur_mask + 0.20 * thresholded, 0.0, 1.0)

    thresholded = (blur_mask > 0.22).astype(np.float32)
    support = cv2.GaussianBlur(
        thresholded,
        (0, 0),
        sigmaX=max(0.30, 0.12 * sigma + 0.24),
        sigmaY=max(0.30, 0.12 * sigma + 0.24),
        borderType=cv2.BORDER_REPLICATE,
    )
    return np.clip(0.34 * binary + 0.30 * blur_mask + 0.36 * support, 0.0, 1.0)


def blur_particle(
    delta: np.ndarray,
    mask: np.ndarray,
    sigma: float,
    *,
    disk_radius_scale: float,
    disk_blend: float,
    mask_softness_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    if sigma <= 0:
        return delta.copy(), mask.copy()
    sigma = float(max(sigma, 1e-3))
    disk_blend = float(np.clip(disk_blend, 0.0, 1.0))
    filled_mask = fill_binary_holes(mask >= 0.35).astype(np.float32)
    if filled_mask.sum() > 0:
        masked = delta[filled_mask > 0]
        pedestal = float(np.quantile(masked, 0.45))
        source_delta = np.maximum(delta, filled_mask * pedestal * 0.92)
    else:
        source_delta = delta

    gaussian_sigma = max(0.35, sigma * 0.42)
    disk_radius = max(1, int(round(sigma * disk_radius_scale)))

    delta_gauss = cv2.GaussianBlur(
        source_delta,
        (0, 0),
        sigmaX=gaussian_sigma,
        sigmaY=gaussian_sigma,
        borderType=cv2.BORDER_REPLICATE,
    )
    delta_disk = apply_disk_psf(delta_gauss, disk_radius)
    attenuation = 1.0 / (1.0 + 0.09 * sigma**1.35)
    delta_blur = attenuation * ((1.0 - disk_blend) * delta_gauss + disk_blend * delta_disk)

    mask_sigma = max(0.28, sigma * mask_softness_scale)
    mask_gauss = cv2.GaussianBlur(mask, (0, 0), sigmaX=mask_sigma, sigmaY=mask_sigma, borderType=cv2.BORDER_REPLICATE)
    support_disk = apply_disk_psf(filled_mask, max(1, disk_radius))
    support_gauss = cv2.GaussianBlur(
        support_disk,
        (0, 0),
        sigmaX=max(0.28, sigma * 0.18),
        sigmaY=max(0.28, sigma * 0.18),
        borderType=cv2.BORDER_REPLICATE,
    )
    mask_blur = np.clip(0.42 * mask_gauss + 0.58 * support_gauss, 0.0, 1.0)
    return delta_blur, mask_blur


def equivalent_diameter(area_px: float) -> float:
    return math.sqrt(max(4.0 * area_px / math.pi, 1e-6))


def halo_from_mask(mask: np.ndarray, sigma: float, strength: float, width_scale: float, threshold: float) -> np.ndarray:
    if strength <= 0 or sigma < 0.9:
        return np.zeros_like(mask, dtype=np.float32)
    halo_sigma = max(0.6, sigma * width_scale)
    blurred = cv2.GaussianBlur(mask, (0, 0), sigmaX=halo_sigma, sigmaY=halo_sigma, borderType=cv2.BORDER_REPLICATE)
    halo = np.maximum(0.0, blurred - np.clip(mask, 0.0, 1.0))
    halo = np.maximum(0.0, halo - threshold)
    if halo.max() > 1e-6:
        halo /= halo.max()
    halo = np.power(np.clip(halo, 0.0, 1.0), 1.35)
    fade = min(1.0, max(0.0, (sigma - 0.8) / 2.2))
    return halo * strength * fade


def paste_particle(
    canvas: np.ndarray,
    delta: np.ndarray,
    alpha: np.ndarray,
    x: int,
    y: int,
) -> None:
    h, w = delta.shape
    roi = canvas[y : y + h, x : x + w]
    roi -= delta * alpha
    canvas[y : y + h, x : x + w] = roi


def render_dataset(args: argparse.Namespace) -> None:
    bank = load_bank(args.bank_dir)
    background_bank = load_background_bank(args.background_bank_dir)
    real_stats = load_real_stats(args.stats_file)
    all_groups = group_images_by_sample(args.dataset_root)
    if not all_groups:
        raise SystemExit(f"No source images found under {args.dataset_root}")

    sample_ids = sorted({entry.sample_id for entry in bank})
    if args.sample_id:
        if args.sample_id not in sample_ids:
            raise SystemExit(f"Sample {args.sample_id} not found in particle bank")
        sample_ids = [args.sample_id]

    bank_by_sample: dict[str, list[ParticleEntry]] = {sample_id: [] for sample_id in sample_ids}
    for entry in bank:
        if entry.sample_id in bank_by_sample:
            bank_by_sample[entry.sample_id].append(entry)

    for sample_id in sample_ids:
        if not bank_by_sample[sample_id]:
            raise SystemExit(f"No particles available for sample {sample_id}")
        if sample_id not in all_groups or not all_groups[sample_id]:
            raise SystemExit(f"No background source images available for sample {sample_id}")

    rng = random.Random(args.seed)
    canvas_w, canvas_h = int(args.canvas_size[0]), int(args.canvas_size[1])
    out = args.output_dir
    for name in ("defocused_images", "clear_images", "true_masks", "defocus_maps", "defocus_masks", "overlap_maps"):
        (out / name).mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []

    def sample_axial_depth() -> float:
        low, high = float(args.depth_range[0]), float(args.depth_range[1])
        if high <= low:
            return low
        near = min(abs(low), abs(high), 0.18)
        if rng.random() < args.in_focus_probability:
            return rng.uniform(-near, near)
        if rng.random() < 0.5:
            return rng.uniform(low, -near if -near > low else low)
        return rng.uniform(near if near < high else high, high)

    def depth_to_sigma(axial_depth: float, eq_diameter_px: float) -> float:
        low, high = float(args.defocus_range[0]), float(args.defocus_range[1])
        if high <= low:
            return low
        diameter_term = (max(eq_diameter_px, 1e-3) / max(float(args.diameter_reference), 1e-3)) ** float(args.diameter_exponent)
        depth_term = abs(axial_depth) ** float(args.depth_falloff)
        sigma = float(args.defocus_floor) + (high - float(args.defocus_floor)) * diameter_term * depth_term
        return float(np.clip(sigma, low, high))

    def get_sample_stats(sample_id: str) -> dict | None:
        if real_stats is None:
            return None
        return real_stats.get("samples", {}).get(sample_id)

    def sample_particle_total(sample_id: str) -> int:
        sample_stats = get_sample_stats(sample_id)
        if args.sampling_mode != "real-stats" or sample_stats is None:
            return rng.randint(args.particles_range[0], args.particles_range[1])
        counts = sample_stats.get("image_particle_counts") or []
        image_area = float(sample_stats.get("image_area") or 1.0)
        if not counts:
            return rng.randint(args.particles_range[0], args.particles_range[1])
        ref_count = float(rng.choice(counts))
        scaled = ref_count * ((canvas_w * canvas_h) / image_area)
        jitter = rng.uniform(0.90, 1.10)
        count = int(round(max(1.0, scaled * jitter)))
        return max(1, count)

    def sample_target_diameter(entry: ParticleEntry | None, sample_id: str, *, prefer_small: bool = False) -> float:
        sample_stats = get_sample_stats(sample_id)
        template_eq = equivalent_diameter(entry.area) if entry is not None else 8.0
        if args.sampling_mode != "real-stats" or sample_stats is None:
            scale = rng.uniform(args.scale_range[0], args.scale_range[1])
            return template_eq * scale
        diameters = sample_stats.get("eq_diameter_px") or []
        if not diameters:
            scale = rng.uniform(args.scale_range[0], args.scale_range[1])
            return template_eq * scale
        if prefer_small:
            limit = float(args.procedural_small_max_eq)
            small_pool = [float(value) for value in diameters if float(value) <= limit]
            if small_pool:
                target = float(rng.choice(small_pool)) * rng.uniform(0.94, 1.08)
            else:
                sorted_vals = sorted(float(value) for value in diameters)
                cutoff = max(1, int(0.35 * len(sorted_vals)))
                target = float(rng.choice(sorted_vals[:cutoff])) * rng.uniform(0.94, 1.08)
        else:
            target = float(rng.choice(diameters)) * rng.uniform(0.92, 1.08)
        return max(1.5, target)

    def sample_target_mean_delta(sample_id: str) -> float:
        sample_stats = get_sample_stats(sample_id)
        if args.sampling_mode != "real-stats" or sample_stats is None:
            return float(rng.uniform(12.0, 28.0))
        target_deltas = sample_stats.get("mean_delta") or []
        if not target_deltas:
            return float(rng.uniform(12.0, 28.0))
        return float(rng.choice(target_deltas))

    def sample_darkness_scale(entry: ParticleEntry, sample_id: str) -> tuple[float, float]:
        target = sample_target_mean_delta(sample_id)
        scale = target / max(entry.mean_delta, 1e-3)
        scale = float(np.clip(scale * rng.uniform(0.94, 1.06), args.darkness_range[0], args.darkness_range[1]))
        return scale, target

    def sample_stats_sigma(sample_id: str) -> float | None:
        sample_stats = get_sample_stats(sample_id)
        if args.sampling_mode != "real-stats" or sample_stats is None:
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

    for index in range(args.count):
        if args.sample_mode == "single":
            image_sample = sample_ids[index % len(sample_ids)] if not args.sample_id else args.sample_id
        else:
            image_sample = rng.choice(sample_ids)

        if background_bank.get(image_sample):
            background, background_source, background_foreground_fraction = choose_background_from_bank(
                background_bank[image_sample],
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                target_mean=float(args.background_target_mean),
                target_std=float(args.background_target_std),
                camera_texture=True,
                args=args,
                rng=rng,
            )
            background_mode = "patch-bank"
        else:
            background_path = rng.choice(all_groups[image_sample])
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
            background_mode = "direct-cleaned"

        clear_canvas = background.copy()
        defocus_canvas = background.copy()
        true_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        defocus_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        defocus_map = np.zeros((canvas_h, canvas_w), dtype=np.float32)
        occupancy = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        overlap_map = np.zeros((canvas_h, canvas_w), dtype=np.uint16)

        particle_total = sample_particle_total(image_sample)
        particle_records: list[dict] = []
        used = 0

        if args.sample_mode == "single":
            particle_pool = bank_by_sample[image_sample]
        else:
            mixed_pool = []
            for sample_id in sample_ids:
                mixed_pool.extend(bank_by_sample[sample_id])
            particle_pool = mixed_pool

        particle_entries = list(weighted_choice(rng, particle_pool, particle_total))
        desired_small = int(round(particle_total * float(np.clip(args.procedural_small_ratio, 0.0, 1.0))))
        procedural_small_used = 0
        entry_index = 0

        for particle_index in range(particle_total):
            remaining_total = max(1, particle_total - particle_index)
            remaining_small = max(0, desired_small - procedural_small_used)
            use_procedural_small = remaining_small > 0 and rng.random() < (remaining_small / remaining_total)

            if use_procedural_small:
                target_eq = min(
                    sample_target_diameter(None, image_sample, prefer_small=True),
                    float(args.procedural_small_max_eq) * rng.uniform(0.88, 1.02),
                )
                target_mean_delta = sample_target_mean_delta(image_sample)
                sharp_delta, sharp_mask, source_meta = build_procedural_small_particle(
                    target_eq=target_eq,
                    target_mean_delta=target_mean_delta,
                    rng=rng,
                )
                scale = 1.0
                angle_deg = 0.0
                darkness_scale = 1.0
                source_sample_id = image_sample
                procedural_small_used += 1
            else:
                entry = particle_entries[entry_index]
                entry_index += 1
                raw_delta, raw_mask = load_particle_arrays(entry)
                template_eq = equivalent_diameter(entry.area)
                target_eq = sample_target_diameter(entry, image_sample)
                scale = float(np.clip(target_eq / max(template_eq, 1e-3), args.scale_range[0], args.scale_range[1]))
                angle_deg = rng.uniform(args.angle_range[0], args.angle_range[1])
                darkness_scale, target_mean_delta = sample_darkness_scale(entry, image_sample)
                flip = rng.random() < 0.5

                sharp_delta, sharp_mask = transform_particle(
                    delta=raw_delta,
                    mask=raw_mask,
                    scale=scale,
                    angle_deg=angle_deg,
                    flip_horizontal=flip,
                    darkness_scale=darkness_scale,
                )
                source_meta = {"shape_mode": "template", "source_type": "bank"}
                source_sample_id = entry.sample_id

            if sharp_mask.sum() < 8:
                continue

            particle_h, particle_w = sharp_delta.shape
            if particle_w >= canvas_w or particle_h >= canvas_h:
                continue

            sharp_binary = (sharp_mask >= 0.5).astype(np.uint8)
            binary_area = int(sharp_binary.sum())
            if binary_area == 0:
                continue
            eq_diameter_px = equivalent_diameter(binary_area)
            sharp_delta = densify_particle_delta(
                sharp_delta,
                sharp_mask,
                eq_diameter_px=eq_diameter_px,
                fill_strength=float(args.center_fill_strength),
            )

            placed = False
            for _ in range(args.placement_attempts):
                x = rng.randint(0, canvas_w - particle_w)
                y = rng.randint(0, canvas_h - particle_h)
                occ_roi = occupancy[y : y + particle_h, x : x + particle_w]
                overlap = int((occ_roi & sharp_binary).sum())
                if overlap / binary_area > args.max_overlap_fraction:
                    continue
                placed = True
                break
            if not placed:
                continue

            axial_depth = sample_axial_depth()
            sigma_physics = depth_to_sigma(axial_depth, eq_diameter_px)
            sigma_stats = sample_stats_sigma(image_sample)
            if sigma_stats is None:
                sigma = sigma_physics
            else:
                blend = float(np.clip(args.stats_blend_weight, 0.0, 1.0))
                sigma = (1.0 - blend) * sigma_physics + blend * sigma_stats
            sharp_delta, sharp_support = build_absorption_field(
                sharp_delta,
                sharp_mask,
                eq_diameter_px=eq_diameter_px,
                sigma=sigma,
                absorption_blend=float(args.absorption_blend),
                rng=rng,
            )
            blur_delta, blur_mask = blur_particle(
                sharp_delta,
                sharp_support,
                sigma,
                disk_radius_scale=float(args.disk_blur_radius_scale),
                disk_blend=float(args.disk_blend),
                mask_softness_scale=float(args.mask_softness_scale),
            )
            halo_alpha = halo_from_mask(
                blur_mask,
                sigma=sigma,
                strength=float(args.halo_strength) * min(1.0, eq_diameter_px / max(float(args.diameter_reference), 1e-3)),
                width_scale=float(args.halo_width_scale),
                threshold=float(args.halo_threshold),
            )
            halo_delta = blur_delta * (0.10 + 0.10 * min(1.0, sigma / max(args.defocus_range[1], 1e-6)))
            clear_support = build_optical_support(
                sharp_mask,
                sharp_support,
                eq_diameter_px=eq_diameter_px,
                sigma=0.0,
                rng=rng,
            )
            defocus_support = build_optical_support(
                sharp_mask,
                blur_mask,
                eq_diameter_px=eq_diameter_px,
                sigma=sigma,
                rng=rng,
            )

            paste_particle(clear_canvas, sharp_delta, clear_support, x, y)
            paste_particle(defocus_canvas, blur_delta, defocus_support, x, y)
            paste_particle(defocus_canvas, halo_delta, halo_alpha, x, y)

            true_roi = true_mask[y : y + particle_h, x : x + particle_w]
            true_roi = np.maximum(true_roi, sharp_binary * 255)
            true_mask[y : y + particle_h, x : x + particle_w] = true_roi

            occ_roi = occupancy[y : y + particle_h, x : x + particle_w]
            occupancy[y : y + particle_h, x : x + particle_w] = np.maximum(occ_roi, sharp_binary)

            overlap_roi = overlap_map[y : y + particle_h, x : x + particle_w]
            overlap_roi = overlap_roi + sharp_binary.astype(np.uint16)
            overlap_map[y : y + particle_h, x : x + particle_w] = overlap_roi

            map_roi = defocus_map[y : y + particle_h, x : x + particle_w]
            map_roi = np.maximum(map_roi, defocus_support * sigma)
            defocus_map[y : y + particle_h, x : x + particle_w] = map_roi

            if sigma >= args.defocus_threshold:
                def_roi = defocus_mask[y : y + particle_h, x : x + particle_w]
                def_roi = np.maximum(def_roi, (defocus_support >= 0.22).astype(np.uint8) * 255)
                defocus_mask[y : y + particle_h, x : x + particle_w] = def_roi

            particle_records.append(
                {
                    "sample_id": source_sample_id,
                    "x": x,
                    "y": y,
                    "width": particle_w,
                    "height": particle_h,
                    "equivalent_diameter_px": eq_diameter_px,
                    "scale": scale,
                    "angle_deg": angle_deg,
                    "darkness_scale": darkness_scale,
                    "axial_depth": axial_depth,
                    "sigma_physics": sigma_physics,
                    "sigma_stats": sigma_stats,
                    "defocus_sigma": sigma,
                    "halo_peak": float(halo_alpha.max()) if halo_alpha.size else 0.0,
                    "source_type": source_meta["source_type"],
                    "shape_mode": source_meta["shape_mode"],
                    "target_mean_delta": target_mean_delta,
                    "clear_support_mean": float(clear_support.mean()),
                    "defocus_support_mean": float(defocus_support.mean()),
                }
            )
            used += 1

        if args.camera_poisson_scale > 0:
            clipped = np.clip(defocus_canvas, 0.0, 255.0)
            poisson = np.random.default_rng(args.seed + index + 1000).poisson(clipped).astype(np.float32) - clipped
            defocus_canvas = defocus_canvas + poisson * float(args.camera_poisson_scale)

        if rng.random() < float(args.camera_post_blur_prob):
            low_sigma, high_sigma = float(args.camera_post_blur_sigma_range[0]), float(args.camera_post_blur_sigma_range[1])
            if high_sigma > 0 and high_sigma >= low_sigma:
                blur_sigma = rng.uniform(max(0.0, low_sigma), max(low_sigma, high_sigma))
                if blur_sigma > 0:
                    defocus_canvas = cv2.GaussianBlur(
                        defocus_canvas,
                        (0, 0),
                        sigmaX=blur_sigma,
                        sigmaY=blur_sigma,
                        borderType=cv2.BORDER_REPLICATE,
                    )

        if args.final_blur_sigma > 0:
            defocus_canvas = cv2.GaussianBlur(
                defocus_canvas,
                (0, 0),
                sigmaX=args.final_blur_sigma,
                sigmaY=args.final_blur_sigma,
                borderType=cv2.BORDER_REPLICATE,
            )

        if args.noise_std > 0:
            noise = np.random.default_rng(args.seed + index).normal(0.0, args.noise_std, size=defocus_canvas.shape)
            defocus_canvas = defocus_canvas + noise.astype(np.float32)

        clear_canvas = np.clip(clear_canvas, 0.0, 255.0)
        defocus_canvas = np.clip(defocus_canvas, 0.0, 255.0)

        max_sigma = max(args.defocus_range[1], 1e-6)
        defocus_map_u16 = np.round(np.clip(defocus_map / max_sigma, 0.0, 1.0) * 65535.0).astype(np.uint16)
        overlap_map_u16 = np.clip(overlap_map, 0, 65535).astype(np.uint16)

        image_id = f"{image_sample.replace('#', 's')}_{index:05d}"
        defocused_path = out / "defocused_images" / f"{image_id}.png"
        clear_path = out / "clear_images" / f"{image_id}.png"
        true_mask_path = out / "true_masks" / f"{image_id}.png"
        defocus_map_path = out / "defocus_maps" / f"{image_id}.png"
        defocus_mask_path = out / "defocus_masks" / f"{image_id}.png"
        overlap_map_path = out / "overlap_maps" / f"{image_id}.png"

        save_u8(defocused_path, defocus_canvas)
        save_u8(clear_path, clear_canvas)
        save_u8(true_mask_path, true_mask)
        save_u16(defocus_map_path, defocus_map_u16)
        save_u8(defocus_mask_path, defocus_mask)
        save_u16(overlap_map_path, overlap_map_u16)

        manifest.append(
            {
                "id": image_id,
                "sample_id": image_sample,
                "background_mode": background_mode,
                "background_source": background_source,
                "background_foreground_fraction": background_foreground_fraction,
                "particle_count_requested": particle_total,
                "particle_count_used": used,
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
        print(f"[render-dataset] created {index + 1}/{args.count}: {image_id} with {used} particles")

    write_json(
        out / "manifest.json",
        {
            "dataset_root": str(args.dataset_root),
            "bank_dir": str(args.bank_dir),
            "background_bank_dir": str(args.background_bank_dir) if args.background_bank_dir else None,
            "count": args.count,
            "sample_mode": args.sample_mode,
            "sample_id": args.sample_id,
            "sampling_mode": args.sampling_mode,
            "stats_file": str(args.stats_file) if args.stats_file else None,
            "canvas_size": [canvas_w, canvas_h],
            "parameters": {
                "particles_range": list(args.particles_range),
                "stats_blend_weight": args.stats_blend_weight,
                "scale_range": list(args.scale_range),
                "darkness_range": list(args.darkness_range),
                "angle_range": list(args.angle_range),
                "background_sigma": args.background_sigma,
                "background_detail": args.background_detail,
                "background_close_kernel": args.background_close_kernel,
                "background_smooth_sigma": args.background_smooth_sigma,
                "background_candidate_tries": args.background_candidate_tries,
                "background_inpaint_radius": args.background_inpaint_radius,
                "background_mask_dilate": args.background_mask_dilate,
                "background_target_mean": args.background_target_mean,
                "background_target_std": args.background_target_std,
                "noise_std": args.noise_std,
                "final_blur_sigma": args.final_blur_sigma,
                "camera_fog_sigma": args.camera_fog_sigma,
                "camera_fog_strength": args.camera_fog_strength,
                "camera_column_sigma": args.camera_column_sigma,
                "camera_column_strength": args.camera_column_strength,
                "camera_micro_column_strength": args.camera_micro_column_strength,
                "camera_sensor_noise_std": args.camera_sensor_noise_std,
                "camera_row_noise_std": args.camera_row_noise_std,
                "camera_poisson_scale": args.camera_poisson_scale,
                "camera_post_blur_prob": args.camera_post_blur_prob,
                "camera_post_blur_sigma_range": list(args.camera_post_blur_sigma_range),
                "defocus_range": list(args.defocus_range),
                "defocus_threshold": args.defocus_threshold,
                "in_focus_probability": args.in_focus_probability,
                "depth_range": list(args.depth_range),
                "depth_falloff": args.depth_falloff,
                "diameter_reference": args.diameter_reference,
                "diameter_exponent": args.diameter_exponent,
                "defocus_floor": args.defocus_floor,
                "center_fill_strength": args.center_fill_strength,
                "disk_blur_radius_scale": args.disk_blur_radius_scale,
                "disk_blend": args.disk_blend,
                "mask_softness_scale": args.mask_softness_scale,
                "halo_strength": args.halo_strength,
                "halo_width_scale": args.halo_width_scale,
                "halo_threshold": args.halo_threshold,
                "absorption_blend": args.absorption_blend,
                "procedural_small_ratio": args.procedural_small_ratio,
                "procedural_small_max_eq": args.procedural_small_max_eq,
                "max_overlap_fraction": args.max_overlap_fraction,
                "placement_attempts": args.placement_attempts,
            },
            "items": manifest,
        },
    )
    print(f"[render-dataset] done: saved outputs to {out}")


def normalize_u16_to_u8(path: Path) -> np.ndarray:
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise SystemExit(f"Failed to read image: {path}")
    if arr.dtype == np.uint8:
        return arr
    arr_f = arr.astype(np.float32)
    max_value = float(arr_f.max())
    if max_value <= 0:
        return np.zeros_like(arr, dtype=np.uint8)
    return np.round((arr_f / max_value) * 255.0).astype(np.uint8)


def build_refinement_prompt(sample_id: str, particle_count: int, mean_sigma: float) -> str:
    density_word = "sparse" if particle_count < 80 else "moderate" if particle_count < 180 else "dense"
    blur_word = "mostly in focus" if mean_sigma < 1.5 else "mixed focus" if mean_sigma < 3.5 else "strong defocus"
    return (
        f"Microscopic grayscale particle image, sample {sample_id}, {density_word} particulate field, "
        f"{blur_word}, realistic sensor noise, nonuniform illumination, preserve particle geometry."
    )


def prepare_diffusion_package(args: argparse.Namespace) -> None:
    input_dir = args.input_dir
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Missing manifest: {manifest_path}")
    payload = json.loads(manifest_path.read_text())
    groups = group_images_by_sample(args.dataset_root)

    output_dir = args.output_dir
    image_dir = output_dir / "images"
    control_true_dir = output_dir / "controls" / "true_masks"
    control_defocus16_dir = output_dir / "controls" / "defocus_maps_16"
    control_defocus8_dir = output_dir / "controls" / "defocus_maps_8"
    control_overlap16_dir = output_dir / "controls" / "overlap_maps_16"
    control_overlap8_dir = output_dir / "controls" / "overlap_maps_8"
    control_mask_dir = output_dir / "controls" / "defocus_masks"
    prompt_path = output_dir / "prompts.jsonl"
    for directory in (
        image_dir,
        control_true_dir,
        control_defocus16_dir,
        control_defocus8_dir,
        control_overlap16_dir,
        control_overlap8_dir,
        control_mask_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    link_or_copy = shutil.copy2 if args.copy_files else os_link_or_copy
    prompt_lines: list[str] = []
    package_items: list[dict] = []

    if args.include_style_refs:
        style_root = output_dir / "style_refs"
        style_root.mkdir(parents=True, exist_ok=True)
        for sample_id, image_paths in groups.items():
            sample_dir = style_root / sample_id.replace("#", "s")
            sample_dir.mkdir(parents=True, exist_ok=True)
            for ref_path in image_paths[: args.style_refs_per_sample]:
                link_or_copy(ref_path, sample_dir / ref_path.name)

    for item in payload["items"]:
        image_id = item["id"]
        sample_id = item["sample_id"]
        src_image = Path(item["defocused_image"])
        src_true = Path(item["true_mask"])
        src_defocus16 = Path(item["defocus_map"])
        src_defocus_mask = Path(item["defocus_mask"])
        overlap_value = item.get("overlap_map")
        src_overlap16 = Path(overlap_value) if overlap_value else None

        dst_image = image_dir / src_image.name
        dst_true = control_true_dir / src_true.name
        dst_defocus16 = control_defocus16_dir / src_defocus16.name
        dst_defocus8 = control_defocus8_dir / src_defocus16.name
        dst_mask = control_mask_dir / src_defocus_mask.name

        link_or_copy(src_image, dst_image)
        link_or_copy(src_true, dst_true)
        link_or_copy(src_defocus16, dst_defocus16)
        link_or_copy(src_defocus_mask, dst_mask)
        save_u8(dst_defocus8, normalize_u16_to_u8(src_defocus16))

        overlap_dst16 = None
        overlap_dst8 = None
        if src_overlap16 is not None and src_overlap16.exists():
            overlap_dst16 = control_overlap16_dir / src_overlap16.name
            overlap_dst8 = control_overlap8_dir / src_overlap16.name
            link_or_copy(src_overlap16, overlap_dst16)
            save_u8(overlap_dst8, normalize_u16_to_u8(src_overlap16))

        particle_records = item.get("particle_records", [])
        mean_sigma = float(np.mean([record["defocus_sigma"] for record in particle_records])) if particle_records else 0.0
        prompt = build_refinement_prompt(sample_id=sample_id, particle_count=int(item["particle_count_used"]), mean_sigma=mean_sigma)
        prompt_lines.append(
            json.dumps(
                {
                    "id": image_id,
                    "image": str(dst_image),
                    "prompt": prompt,
                    "sample_id": sample_id,
                },
                ensure_ascii=False,
            )
        )
        package_items.append(
            {
                "id": image_id,
                "sample_id": sample_id,
                "image": str(dst_image),
                "true_mask": str(dst_true),
                "defocus_map_16": str(dst_defocus16),
                "defocus_map_8": str(dst_defocus8),
                "defocus_mask": str(dst_mask),
                "overlap_map_16": str(overlap_dst16) if overlap_dst16 else None,
                "overlap_map_8": str(overlap_dst8) if overlap_dst8 else None,
                "prompt": prompt,
            }
        )

    prompt_path.write_text("\n".join(prompt_lines) + ("\n" if prompt_lines else ""), encoding="utf-8")
    write_json(
        output_dir / "package_manifest.json",
        {
            "input_dir": str(input_dir),
            "dataset_root": str(args.dataset_root),
            "include_style_refs": args.include_style_refs,
            "style_refs_per_sample": args.style_refs_per_sample,
            "copy_files": args.copy_files,
            "items": package_items,
        },
    )
    print(f"[prepare-diffusion-package] done: saved package to {output_dir}")


def os_link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        dst.hardlink_to(src)
    except Exception:
        shutil.copy2(src, dst)


def main() -> None:
    args = parse_args()
    if args.command == "build-bank":
        extract_particle_bank(args)
        return
    if args.command == "analyze-real-stats":
        analyze_real_stats(args)
        return
    if args.command == "build-background-bank":
        build_background_bank(args)
        return
    if args.command == "render-dataset":
        render_dataset(args)
        return
    if args.command == "prepare-diffusion-package":
        prepare_diffusion_package(args)
        return
    raise SystemExit(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
