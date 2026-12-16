"""Extract single-bean RGBA crops out of a YOLO-format grouped-bean dataset.

Every labeled box becomes one paste-source crop (alpha-masked via GrabCut,
seeded from the box). Output is a per-class folder tree — the same shape
Classification_1/Classification_2 already use — so the compositor can treat
every pool the same way regardless of where its crops came from.

All pools share one output root — organized by SCA class only, no per-dataset
folder. Multiple calls with the same --out merge automatically (source_dataset
per crop defaults to --root's folder name, already a good human-readable label
for both datasets below).

Usage:
    python extract_crops.py --root "data/external/coffee-bean-defect.v3i.yolov8" --out data/synthetic/pools \
        --allowed-stems-csv data/processed/detector_multiclass/real/real_manifest.csv
    python extract_crops.py --root "data/external/Synthetic_Green Coffee Beans R3.v1i.yolov8" --out data/synthetic/pools

--allowed-stems-csv is required whenever --root's val/test is also used as REAL
detector eval data (i.e. coffee-bean-defect): build_real_detector_split.py's
stratified split reassigns images across the original train/valid/test folder
boundaries, so "only pull from the train/ folder" (the old --splits mechanism)
no longer reliably means "only pull from train-assigned images." Passing the
manifest that split actually produced and filtering to split=="train" there is
the only way to keep the eval-safety guarantee (never leak val/test bean
appearances into synthetic training scenes) after re-splitting.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

from common import (
    crop_to_content,
    bgr_to_rgba,
    grabcut_alpha,
    read_yolo_names,
    to_sca_category,
    write_pool_manifest_rows,
)

SPLITS = ("train", "valid", "test")


def denormalize_box(cx: float, cy: float, w: float, h: float, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    bw, bh = w * img_w, h * img_h
    x0 = int((cx * img_w) - bw / 2)
    y0 = int((cy * img_h) - bh / 2)
    return x0, y0, int(bw), int(bh)


def load_allowed_stems(manifest_csv: Path, split: str = "train") -> set[str]:
    """sample_id values from a real_manifest.csv with the given split — used
    to filter which images extract_dataset pulls crops from, since the
    stratified split (build_real_detector_split.py) can assign an image to
    train regardless of which original train/valid/test folder it's sitting in."""
    with manifest_csv.open(newline="", encoding="utf-8") as f:
        return {row["sample_id"] for row in csv.DictReader(f) if row["split"] == split}


def extract_dataset(
    root: Path,
    out_dir: Path,
    margin_frac: float,
    limit: int | None,
    splits: tuple[str, ...] = SPLITS,
    allowed_stems: set[str] | None = None,
) -> int:
    names = read_yolo_names(root / "data.yaml")
    if not names:
        print(f"WARNING: could not parse class names from {root / 'data.yaml'}", file=sys.stderr)

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    count = 0

    for split in splits:
        images_dir = root / split / "images"
        labels_dir = root / split / "labels"
        if not images_dir.exists():
            continue

        for label_path in sorted(labels_dir.glob("*.txt")):
            if allowed_stems is not None and label_path.stem not in allowed_stems:
                continue
            if limit is not None and count >= limit:
                break
            image_path = None
            for ext in (".jpg", ".jpeg", ".png"):
                candidate = images_dir / (label_path.stem + ext)
                if candidate.exists():
                    image_path = candidate
                    break
            if image_path is None:
                continue

            img = cv2.imread(str(image_path))
            if img is None:
                continue
            img_h, img_w = img.shape[:2]

            lines = [ln.strip() for ln in label_path.read_text().splitlines() if ln.strip()]
            for idx, line in enumerate(lines):
                if limit is not None and count >= limit:
                    break
                parts = line.split()
                if len(parts) != 5:
                    continue
                cls_id, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
                x0, y0, bw, bh = denormalize_box(cx, cy, w, h, img_w, img_h)

                margin_x, margin_y = int(bw * margin_frac), int(bh * margin_frac)
                cx0 = max(x0 - margin_x, 0)
                cy0 = max(y0 - margin_y, 0)
                cx1 = min(x0 + bw + margin_x, img_w)
                cy1 = min(y0 + bh + margin_y, img_h)
                if cx1 - cx0 < 8 or cy1 - cy0 < 8:
                    continue

                crop_bgr = img[cy0:cy1, cx0:cx1]
                # Probable-fg rect is the original box, offset into the crop's frame.
                fg_rect = (
                    max(x0 - cx0, 0),
                    max(y0 - cy0, 0),
                    min(bw, crop_bgr.shape[1] - 1),
                    min(bh, crop_bgr.shape[0] - 1),
                )
                if fg_rect[2] <= 0 or fg_rect[3] <= 0:
                    continue

                alpha = grabcut_alpha(crop_bgr, fg_rect)
                rgba = crop_to_content(bgr_to_rgba(crop_bgr, alpha))
                if rgba.shape[0] < 6 or rgba.shape[1] < 6:
                    continue

                raw_class = names.get(cls_id, str(cls_id))
                sca_category = to_sca_category(raw_class)
                bucket = sca_category or f"unresolved_{raw_class.replace(' ', '_')}"

                class_dir = out_dir / bucket
                class_dir.mkdir(parents=True, exist_ok=True)
                crop_id = f"{root.name}_{label_path.stem}_{idx}"
                out_path = class_dir / f"{crop_id}.png"
                cv2.imwrite(str(out_path), rgba)

                manifest_rows.append(
                    {
                        "pool_crop_id": crop_id,
                        "source_dataset": root.name,
                        "source_image": image_path.name,
                        "raw_class_name": raw_class,
                        "sca_category": sca_category or "",
                        "px_w": rgba.shape[1],
                        "px_h": rgba.shape[0],
                    }
                )
                count += 1

    write_pool_manifest_rows(out_dir / "pool_manifest.csv", manifest_rows)
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path, help="YOLO dataset root (has data.yaml + train/valid/test)")
    ap.add_argument("--out", required=True, type=Path, help="Output pool directory")
    ap.add_argument("--margin-frac", type=float, default=0.15, help="Crop padding around each box, as fraction of box size")
    ap.add_argument("--limit", type=int, default=None, help="Cap number of crops extracted (smoke-testing)")
    ap.add_argument(
        "--splits",
        default="train,valid,test",
        help="Comma-separated original folder names to scan for label files. Always scan all three when using "
        "--allowed-stems-csv (the manifest, not the folder, decides eval-safety); only restrict this if the "
        "dataset was never re-split (i.e. no --allowed-stems-csv given).",
    )
    ap.add_argument(
        "--allowed-stems-csv",
        type=Path,
        default=None,
        help="real_manifest.csv from build_real_detector_split.py — restricts extraction to split==train "
        "image stems per that file, regardless of which original folder they're physically in. Required "
        "whenever --root's images are also used as real eval data (coffee-bean-defect) after re-splitting.",
    )
    args = ap.parse_args()

    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    allowed = load_allowed_stems(args.allowed_stems_csv) if args.allowed_stems_csv else None
    n = extract_dataset(args.root, args.out, args.margin_frac, args.limit, splits, allowed)
    print(f"Extracted {n} crops from {args.root} -> {args.out}")


if __name__ == "__main__":
    main()
