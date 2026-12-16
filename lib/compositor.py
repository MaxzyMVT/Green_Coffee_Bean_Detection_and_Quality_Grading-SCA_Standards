"""Build synthetic multi-bean tray scenes for detector training (Stage A).

Consumes one or more "pools" — directories of per-class-subfolder crop images,
either RGBA (from extract_crops.py / prep_plain_pool.py) or plain RGB
single-bean photos (the compositor alpha-extracts those on load). Pools are
organized by SCA class only, not by source dataset — per-crop origin still
traces back via each pool's pool_manifest.csv `source_dataset` column
(looked up by filename stem, not inferred from directory structure).

Rules enforced here per 1_planning/design/MODEL_DEV_PLAN.md step 1.6:
- every output image/label is tagged source=synthetic
- every output sample_id is assigned split=train — never val/test
- a configurable fraction of beans are deliberately placed touching/overlapping
  an already-placed bean, since that's the case real data underrepresents early
  and the case the detector's touching-bean recall gate cares about most

Usage:
    python compositor.py \
        --pools data/synthetic/pools \
        --out data/synthetic/detector_scenes \
        --num-scenes 500 --min-beans 12 --max-beans 25 --touching-frac 0.35 \
        --target-px-min 55 --target-px-max 90
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from common import (
    KNOWN_SCA_CATEGORIES,
    TRAINABLE_CLASS_ID,
    bgr_to_rgba,
    crop_to_content,
    grabcut_alpha,
    sca_class_group,
    to_sca_category,
)

IMG_EXTS = (".png", ".jpg", ".jpeg")


def load_pools(pool_dirs: list[Path]) -> dict[str, list[Path]]:
    """bucket name (resolved sca_category, or raw folder name if unresolved) -> crop file paths."""
    buckets: dict[str, list[Path]] = {}
    for pool_dir in pool_dirs:
        if not pool_dir.exists():
            print(f"WARNING: pool dir not found, skipping: {pool_dir}", file=sys.stderr)
            continue
        for class_dir in sorted(p for p in pool_dir.iterdir() if p.is_dir()):
            resolved = to_sca_category(class_dir.name)
            bucket = resolved or class_dir.name
            files = [p for p in class_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
            if files:
                buckets.setdefault(bucket, []).extend(files)
    return buckets


def trainable_bucket_names(buckets: dict[str, list[Path]]) -> list[str]:
    """Buckets usable in --class-mode multiclass — excludes unresolved (no CLASS_ID
    exists for them) and reserved (never a training label) classes. Applied at
    sampling time, not per-instance: an excluded bucket's crops are never pasted
    into a multi-class scene at all, rather than pasted-but-unlabeled — an unlabeled
    foreground object next to labeled ones is a false negative the detection loss
    would otherwise be penalized against."""
    return [b for b in buckets if b in TRAINABLE_CLASS_ID]


def load_provenance(pool_dirs: list[Path]) -> dict[str, str]:
    """crop filename stem -> source_dataset, read from each pool's pool_manifest.csv.

    Directory structure no longer encodes origin (pools are merged by class), so
    this is the only place origin provenance comes from.
    """
    provenance: dict[str, str] = {}
    for pool_dir in pool_dirs:
        manifest_path = pool_dir / "pool_manifest.csv"
        if not manifest_path.exists():
            continue
        with manifest_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                provenance[row["pool_crop_id"]] = row["source_dataset"]
    return provenance


def load_crop_rgba(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"could not read {path}")
    if img.ndim == 3 and img.shape[2] == 4:
        return crop_to_content(img)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    alpha = grabcut_alpha(img, fg_rect=None)
    return crop_to_content(bgr_to_rgba(img, alpha))


def rotate_rgba(rgba: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = rgba.shape[:2]
    center = (w / 2, h / 2)
    m = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += new_w / 2 - center[0]
    m[1, 2] += new_h / 2 - center[1]
    return cv2.warpAffine(rgba, m, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def scale_to_target(rgba: np.ndarray, target_px: int) -> np.ndarray:
    h, w = rgba.shape[:2]
    scale = target_px / max(h, w)
    new_w, new_h = max(int(w * scale), 1), max(int(h * scale), 1)
    return cv2.resize(rgba, (new_w, new_h), interpolation=cv2.INTER_AREA)


def make_background(size: int, bg_pool: list[Path] | None, rng: random.Random) -> np.ndarray:
    if bg_pool:
        bg = cv2.imread(str(rng.choice(bg_pool)))
        if bg is not None:
            return cv2.resize(bg, (size, size))
    base = rng.randint(215, 240)
    canvas = np.full((size, size, 3), base, dtype=np.int16)
    noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, 4, (size, size, 3))
    canvas = np.clip(canvas + noise, 0, 255).astype(np.uint8)
    return canvas


def boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)


def paste(canvas: np.ndarray, rgba: np.ndarray, x: int, y: int) -> tuple[int, int, int, int] | None:
    ch, cw = canvas.shape[:2]
    h, w = rgba.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, cw), min(y + h, ch)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    src = rgba[y0 - y : y1 - y, x0 - x : x1 - x]
    alpha = src[:, :, 3:4].astype(np.float32) / 255.0
    region = canvas[y0:y1, x0:x1].astype(np.float32)
    blended = region * (1 - alpha) + src[:, :, :3].astype(np.float32) * alpha
    canvas[y0:y1, x0:x1] = blended.astype(np.uint8)

    ys, xs = np.where(src[:, :, 3] > 40)
    if len(xs) == 0:
        return None
    return (x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1)


def place_position(
    rgba_shape: tuple[int, int],
    canvas_size: int,
    placed: list[tuple[int, int, int, int]],
    touching: bool,
    rng: random.Random,
    max_attempts: int = 25,
) -> tuple[int, int]:
    h, w = rgba_shape
    if touching and placed:
        bx0, by0, bx1, by1 = rng.choice(placed)
        bw, bh = bx1 - bx0, by1 - by0
        overlap = rng.uniform(0.15, 0.4)
        dx = rng.uniform(-1, 1) * (bw * (1 - overlap))
        dy = rng.uniform(-1, 1) * (bh * (1 - overlap))
        x = int(bx0 + dx)
        y = int(by0 + dy)
        return x, y

    for _ in range(max_attempts):
        x = rng.randint(0, max(canvas_size - w, 0))
        y = rng.randint(0, max(canvas_size - h, 0))
        candidate = (x, y, x + w, y + h)
        if not any(boxes_overlap(candidate, p) for p in placed):
            return x, y
    # Gave up avoiding overlap — dense trays have incidental touching anyway.
    return rng.randint(0, max(canvas_size - w, 0)), rng.randint(0, max(canvas_size - h, 0))


def generate_scene(
    scene_idx: int,
    buckets: dict[str, list[Path]],
    bucket_names: list[str],
    args: argparse.Namespace,
    rng: random.Random,
    provenance: dict[str, str] | None = None,
) -> tuple[np.ndarray, list[str], list[dict]]:
    canvas = make_background(args.canvas_size, args.backgrounds, rng)
    n_beans = rng.randint(args.min_beans, args.max_beans)

    label_lines: list[str] = []
    manifest_rows: list[dict] = []
    placed_boxes: list[tuple[int, int, int, int]] = []
    sample_id = f"synthetic_{scene_idx:05d}"

    for i in range(n_beans):
        bucket = rng.choice(bucket_names)
        crop_path = rng.choice(buckets[bucket])
        try:
            rgba = load_crop_rgba(crop_path)
        except ValueError:
            continue

        rgba = rotate_rgba(rgba, rng.uniform(-180, 180))
        target_px = rng.randint(args.target_px_min, args.target_px_max)
        rgba = crop_to_content(scale_to_target(rgba, target_px))
        if rgba.shape[0] < 6 or rgba.shape[1] < 6:
            continue

        touching = rng.random() < args.touching_frac
        x, y = place_position((rgba.shape[0], rgba.shape[1]), args.canvas_size, placed_boxes, touching, rng)
        box = paste(canvas, rgba, x, y)
        if box is None:
            continue
        placed_boxes.append(box)

        x0, y0, x1, y1 = box
        cx = (x0 + x1) / 2 / args.canvas_size
        cy = (y0 + y1) / 2 / args.canvas_size
        bw = (x1 - x0) / args.canvas_size
        bh = (y1 - y0) / args.canvas_size

        # `bucket` is already the resolved sca_category when known (load_pools resolves
        # folder names up front); anything still unresolved was bucketed under its raw
        # folder name instead, so a lookup miss here means "detector-only, no classifier label".
        resolved = bucket if bucket in KNOWN_SCA_CATEGORIES else ""
        class_mode = getattr(args, "class_mode", "agnostic")
        if class_mode == "multiclass":
            # bucket_names should already be pre-filtered to TRAINABLE_CLASS_ID
            # (see trainable_bucket_names) — this is a hard stop, not a soft skip,
            # because a class-agnostic label line here would silently mislabel
            # a class-index scene as index 0's class.
            if resolved not in TRAINABLE_CLASS_ID:
                raise ValueError(
                    f"multiclass scene got an untrainable bucket {bucket!r} — "
                    "pass bucket_names from trainable_bucket_names(), not all buckets"
                )
            label_lines.append(f"{TRAINABLE_CLASS_ID[resolved]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        else:
            label_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        crop_id = f"{sample_id}_{i:03d}"
        # Pools are merged by class, not by dataset, so origin can't be read off the
        # directory anymore — look it up from the pool's own manifest by filename stem.
        pool_origin = (provenance or {}).get(crop_path.stem, "unknown")
        manifest_rows.append(
            {
                "crop_id": crop_id,
                "sample_id": sample_id,
                "tile_id": "synthetic",
                "bbox_x": f"{cx:.6f}",
                "bbox_y": f"{cy:.6f}",
                "bbox_w": f"{bw:.6f}",
                "bbox_h": f"{bh:.6f}",
                "sca_category": resolved,
                "sca_class_group": sca_class_group(resolved),
                "binary_label": "" if not resolved else ("good" if resolved == "good" else "bad"),
                "labeler_id": "synthetic_compositor",
                "split": "train",
                "source": "synthetic",
                "source_dataset": pool_origin,
            }
        )

    return canvas, label_lines, manifest_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", nargs="+", required=True, type=Path, help="One or more pool directories (per-class subfolders of crop images)")
    ap.add_argument("--out", required=True, type=Path, help="Output root (writes images/, labels/, synthetic_manifest.csv)")
    ap.add_argument("--backgrounds", type=Path, default=None, help="Optional dir of tray background photos; else a synthesized matte background is used")
    ap.add_argument("--num-scenes", type=int, default=200)
    ap.add_argument("--min-beans", type=int, default=10)
    ap.add_argument("--max-beans", type=int, default=25)
    ap.add_argument("--touching-frac", type=float, default=0.35, help="Fraction of beans deliberately placed touching/overlapping an existing one")
    ap.add_argument("--target-px-min", type=int, default=50, help="Min pasted bean long-axis size in px — match to real tile px/bean")
    ap.add_argument("--target-px-max", type=int, default=90, help="Max pasted bean long-axis size in px")
    ap.add_argument("--canvas-size", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--class-mode",
        choices=["agnostic", "multiclass"],
        default="agnostic",
        help="agnostic: every label is class 0 (Option G detector). multiclass: real CLASS_ID per box "
        "(Option B) — buckets with no trainable class_id (unresolved severity, reserved) are excluded "
        "from sampling entirely, not pasted-but-unlabeled.",
    )
    args = ap.parse_args()

    rng = random.Random(args.seed)
    buckets = load_pools(args.pools)
    if not buckets:
        print("ERROR: no crops found in any pool", file=sys.stderr)
        sys.exit(1)
    bucket_names = trainable_bucket_names(buckets) if args.class_mode == "multiclass" else list(buckets.keys())
    if not bucket_names:
        print("ERROR: no trainable buckets found (multiclass mode) — every pool crop is unresolved", file=sys.stderr)
        sys.exit(1)
    print(f"Loaded {sum(len(buckets[b]) for b in bucket_names)} crops across {len(bucket_names)} buckets: {bucket_names}")
    provenance = load_provenance(args.pools)

    images_dir = args.out / "images" / "train"
    labels_dir = args.out / "labels" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    args.backgrounds = sorted(args.backgrounds.glob("*")) if args.backgrounds and args.backgrounds.exists() else None

    all_manifest_rows: list[dict] = []
    for scene_idx in range(args.num_scenes):
        canvas, label_lines, manifest_rows = generate_scene(scene_idx, buckets, bucket_names, args, rng, provenance)
        sample_id = f"synthetic_{scene_idx:05d}"
        cv2.imwrite(str(images_dir / f"{sample_id}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (labels_dir / f"{sample_id}.txt").write_text("\n".join(label_lines), encoding="utf-8")
        all_manifest_rows.extend(manifest_rows)

    manifest_path = args.out / "synthetic_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "crop_id", "sample_id", "tile_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
            "sca_category", "sca_class_group", "binary_label", "labeler_id", "split", "source", "source_dataset",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_manifest_rows)

    print(f"Wrote {args.num_scenes} scenes ({len(all_manifest_rows)} instances) -> {args.out}")


if __name__ == "__main__":
    main()
