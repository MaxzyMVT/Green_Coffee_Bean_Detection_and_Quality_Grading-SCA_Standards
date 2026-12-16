"""Carve real val/test eval coverage out of the plain single-bean datasets
(Classification_1, Classification_2/Green) that currently go 100% into the
paste-crop pool with nothing held out.

Why this exists: coffee-bean-defect.v3i is the only source with real bbox
val/test, and it only has 9 coarse classes — the finer SCA categories (all 5
Category 1 types included) have zero real eval coverage anywhere, which makes
the Option B trial's own recall gate unmeasurable for most classes (see
2_data/detector/2_validate_detector_dataset.ipynb's headline finding). Classification_1/2
are real photographs, so a held-out slice of them is legitimate real eval data
— just a different, easier domain than a touching-bean tray (isolated single
bean, plain background, whole-image bbox). Report per-class recall from this
source labeled as such, never blended silently into the touching-bean number.

Splits at the SOURCE image level (1_planning/design/MODEL_DEV_PLAN.md's deterministic
eval_holdout_split, same seed/frac the pool builder must also use) so an image
is either pool material or eval material, never both — a held-out image also
still cached in data/synthetic/pools/ would leak into synthetic training scenes.
This script removes the corresponding crops from the pool as part of the same run.
"""
from __future__ import annotations

import sys
from pathlib import Path


import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2

from notebook_helpers import progress
from common import (  # noqa: E402
    TRAINABLE_CLASS_ID,
    alpha_content_bbox,
    eval_holdout_split,
    grabcut_alpha,
    sca_class_group,
    to_sca_category,
)

IMG_EXTS = (".jpg", ".jpeg", ".png")
EVAL_FRAC = 0.45  # raised from 0.2 — real Classification_1/2 pixels never reach real train anyway
# (they either get pasted into synthetic scenes or held out for eval, see module docstring),
# so more held-out here costs nothing in real train, only shrinks the paste-crop pool a bit.
SEED = 0
TILE_ID = "real_single_isolated"


def sources(project_root: Path) -> list[dict]:
    c2_root = project_root / "data" / "external" / "Classification_2(have rosated use green only)"
    return [
        {"root": project_root / "data" / "external" / "Classification_1", "class_name_override": None, "id_tag": None},
        {"root": c2_root / "train" / "Green", "class_name_override": "good", "id_tag": "classification_2_train_green"},
        {"root": c2_root / "test" / "Green", "class_name_override": "good", "id_tag": "classification_2_test_green"},
    ]


def class_dirs_for(root: Path, class_name_override: str | None) -> list[Path]:
    return [d for d in root.iterdir() if d.is_dir()] if class_name_override is None else [root]


def process_source(src: dict, class_mode: str) -> tuple[list[dict], set[tuple[str, str]]]:
    """Returns (manifest rows for held-out eval images, (source_dataset, source_image)
    keys to remove from the pool). Matching by (source_dataset, source_image) rather
    than a reconstructed pool_crop_id — the pool was built across several script
    revisions (an --id-tag fix landed after Classification_2's pool crops already
    existed), so a formula-reconstructed ID doesn't reliably match what's actually
    on disk. source_image (the original filename) is stable regardless of ID history."""
    root, class_name_override, id_tag = src["root"], src["class_name_override"], src["id_tag"]
    source_dataset_label = root.parent.parent.name if id_tag else root.name
    manifest_rows: list[dict] = []
    removed_keys: set[tuple[str, str]] = set()

    for i, class_dir in enumerate(class_dirs_for(root, class_name_override)):
        raw_class = class_name_override or class_dir.name
        sca_category = to_sca_category(raw_class)
        if not sca_category:
            continue  # nothing here should be unresolved (Classification_1/2 have no ambiguous classes), skip defensively

        images = [p for p in class_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
        _pool_images, eval_images = eval_holdout_split(images, EVAL_FRAC, SEED)

        for j, img_path in enumerate(progress(sorted(eval_images), class_dir.name)):
            removed_keys.add((source_dataset_label, img_path.name))
            # Use id_tag (unique per source, e.g. distinguishes train/Green from
            # test/Green), not source_dataset_label (pretty name, identical for
            # both) — two same-named files from different splits would otherwise
            # collide on sample_id even though check_leakage rightly treats that
            # as two different images that need two different IDs.
            id_component = (id_tag or root.name)
            sample_id = f"singlebean_{id_component}_{class_dir.name}_{img_path.stem}".replace(" ", "_").replace("(", "").replace(")", "")

            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            alpha = grabcut_alpha(bgr, fg_rect=None)
            box = alpha_content_bbox(alpha)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            h, w = bgr.shape[:2]
            cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
            bw, bh = (x1 - x0) / w, (y1 - y0) / h

            split = "val" if (i + j) % 2 == 0 else "test"

            if class_mode == "multiclass":
                if sca_category not in TRAINABLE_CLASS_ID:
                    continue
                class_id = TRAINABLE_CLASS_ID[sca_category]
            else:
                class_id = 0

            manifest_rows.append(
                {
                    "crop_id": sample_id,
                    "sample_id": sample_id,
                    "tile_id": TILE_ID,
                    "bbox_x": f"{cx:.6f}",
                    "bbox_y": f"{cy:.6f}",
                    "bbox_w": f"{bw:.6f}",
                    "bbox_h": f"{bh:.6f}",
                    "sca_category": sca_category,
                    "sca_class_group": sca_class_group(sca_category),
                    "binary_label": "good" if sca_category == "good" else "bad",
                    "labeler_id": "build_singlebean_eval",
                    "split": split,
                    "source": "real",
                    "source_dataset": source_dataset_label,
                    "_src_image": img_path,
                    "_class_id": class_id,
                }
            )

    return manifest_rows, removed_keys


def remove_from_pool(pool_dir: Path, keys: set[tuple[str, str]]) -> int:
    """keys: {(source_dataset, source_image), ...} — matches pool_manifest.csv rows
    by original filename + dataset label, not by pool_crop_id (see process_source's
    docstring for why the ID isn't a reliable match key here)."""
    manifest_path = pool_dir / "pool_manifest.csv"
    if not manifest_path.exists():
        return 0
    with manifest_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fieldnames = rows[0].keys() if rows else []

    kept, removed = [], 0
    for row in rows:
        if (row["source_dataset"], row["source_image"]) in keys:
            sca_category = row["sca_category"]
            bucket = sca_category or f"unresolved_{row['raw_class_name'].replace(' ', '_')}"
            crop_file = pool_dir / bucket / f"{row['pool_crop_id']}.png"
            crop_file.unlink(missing_ok=True)
            removed += 1
        else:
            kept.append(row)

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept)
    return removed


def write_into_real_tree(real_dir: Path, rows: list[dict]) -> None:
    for row in rows:
        split = row["split"]
        images_dir = real_dir / "images" / split
        labels_dir = real_dir / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        src_image: Path = row.pop("_src_image")
        class_id = row.pop("_class_id")
        dest_image = images_dir / f"{row['sample_id']}{src_image.suffix.lower()}"
        shutil.copy2(src_image, dest_image)
        (labels_dir / f"{row['sample_id']}.txt").write_text(
            f"{class_id} {row['bbox_x']} {row['bbox_y']} {row['bbox_w']} {row['bbox_h']}\n", encoding="utf-8"
        )


def merge_into_manifest(real_dir: Path, new_rows: list[dict]) -> None:
    manifest_path = real_dir / "real_manifest.csv"
    existing = []
    if manifest_path.exists():
        with manifest_path.open(newline="", encoding="utf-8") as f:
            existing = [r for r in csv.DictReader(f) if r.get("tile_id") != TILE_ID]  # idempotent: drop prior run's rows

    fieldnames = [
        "crop_id", "sample_id", "tile_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
        "sca_category", "sca_class_group", "binary_label", "labeler_id", "split", "source", "source_dataset",
    ]
    clean_new_rows = [{k: r.get(k, "") for k in fieldnames} for r in new_rows]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing + clean_new_rows)


def run(real_dir: Path, pool_dir: Path, class_mode: str, project_root: Path) -> None:
    all_rows: list[dict] = []
    all_removed: set[tuple[str, str]] = set()
    for src in sources(project_root):
        rows, removed = process_source(src, class_mode)
        all_rows.extend(rows)
        all_removed |= removed

    # Clean stale singlebean_ files from a prior run before writing fresh ones.
    for split in ("val", "test"):
        for sub in ("images", "labels"):
            d = real_dir / sub / split
            if d.exists():
                for p in d.glob("singlebean_*"):
                    p.unlink()

    write_into_real_tree(real_dir, all_rows)
    n_removed = remove_from_pool(pool_dir, all_removed)
    merge_into_manifest(real_dir, all_rows)

    by_split: dict[str, int] = {}
    for r in all_rows:
        by_split[r["split"]] = by_split.get(r["split"], 0) + 1
    print(f"Added {len(all_rows)} single-bean eval instances -> {real_dir} ({by_split})")
    print(f"Removed {n_removed} crops from the paste-crop pool ({pool_dir}) to avoid train/eval leakage")
