"""Assemble the REAL detector train/val/test split from coffee-bean-defect.v3i.

Three jobs:
1. **Re-split from scratch, stratified by class** — the source dataset's own
   train/valid/test boundary (from Roboflow) was never stratified for our
   taxonomy: it left ~1,300 `foreign_matter_other` instances sitting in
   val+test while real train got only 30, and left val (671) and test (641)
   wildly imbalanced against *each other* too. We pool all three original
   folders together and reassign per-image via a greedy rarest-class-first
   allocator targeting `train_frac`/`val_frac`/`(1-train_frac-val_frac)` of
   each class's *instance* count — not just image count, since one photo can
   carry many instances of one class or several classes at once.
2. Copy images + re-write labels, either class-agnostic (`0 object`, Option G's
   detector per ADR-001 — doesn't distinguish defect type) or multi-class
   (real CLASS_ID per box, Option B's single detect+classify model).
3. Write a manifest with the original defect label preserved per instance
   (sca_category via the same CLASS_MAP used everywhere else), so this real
   data can also feed classifier training later for its unambiguous classes.

This is the ONLY real-bbox source right now, so its val/test becomes the
project's real-only detector eval set (1_planning/design/MODEL_DEV_PLAN.md step 4). Its
train split is also the one that lib/extract_crops.py should
pull paste-crops from — but note train assignment now crosses the original
train/valid/test folder boundaries, so extract_crops.py must filter by this
script's own split assignment (via --allowed-stems-csv against real_manifest.csv),
not by "which folder was it originally in."

--class-mode multiclass drops any box whose sca_category is unresolved
(black/infested/sour severity — no CLASS_ID exists for them) or reserved
(anomaly_unclassified) from the label file. The image is still copied and
still gets a manifest row either way — only the YOLO label line is skipped,
same as any other box-level exclusion. An image left with zero valid boxes
after filtering is a legitimate YOLO background/negative, not an error.

Usage:
    python build_real_detector_split.py \
        --root data/external/coffee-bean-defect.v3i.yolov8 \
        --out data/processed/detector/real
    python build_real_detector_split.py \
        --root data/external/coffee-bean-defect.v3i.yolov8 \
        --out data/processed/detector_multiclass/real --class-mode multiclass
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

from common import TRAINABLE_CLASS_ID, read_yolo_names, sca_class_group, to_sca_category  # noqa: E402

RAW_SPLIT_DIRS = ("train", "valid", "test")


def _gather_items(root: Path, names: dict[int, str]) -> list[dict]:
    """Pool every labeled image across all 3 original folders, with each
    image's resolved-class instance counts, ignoring which folder it came from."""
    items = []
    for raw_split in RAW_SPLIT_DIRS:
        images_dir = root / raw_split / "images"
        labels_dir = root / raw_split / "labels"
        if not labels_dir.exists():
            continue
        for label_path in sorted(labels_dir.glob("*.txt")):
            image_path = next(
                (images_dir / f"{label_path.stem}{ext}" for ext in (".jpg", ".jpeg", ".png") if (images_dir / f"{label_path.stem}{ext}").exists()),
                None,
            )
            if image_path is None:
                continue
            counts = Counter()
            for line in label_path.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cat = to_sca_category(names.get(int(parts[0]), parts[0]))
                if cat:
                    counts[cat] += 1
            items.append({"stem": label_path.stem, "image_path": image_path, "label_path": label_path, "counts": counts})
    return items


def stratified_split(root: Path, names: dict[int, str], train_frac: float = 0.70, val_frac: float = 0.15, seed: int = 0) -> dict[str, dict]:
    """image stem -> {"split": ..., "image_path": ..., "label_path": ...}.

    Greedy, rarest-class-first: for each resolved class (processed in
    ascending order of total instance count, so the thinnest class gets its
    target satisfied before a common class's images crowd the counts out),
    walk its not-yet-assigned images in a deterministic shuffled order and
    assign each to whichever of val/test/train still needs that class most,
    val/test prioritized until their instance-count targets are met. Images
    with no resolved-class instances (empty or fully-unresolved labels) are
    plain 70/15/15 split afterward — they still matter as background/negative
    training images even though they don't drive any class's ratio.
    """
    items = _gather_items(root, names)
    total_by_class = Counter()
    for it in items:
        total_by_class.update(it["counts"])

    target = {c: {"val": n * val_frac, "test": n * (1 - train_frac - val_frac), "train": n * train_frac} for c, n in total_by_class.items()}
    running = {"train": Counter(), "val": Counter(), "test": Counter()}
    assignment: dict[str, str] = {}
    rng = random.Random(seed)

    for cls in sorted(total_by_class, key=lambda c: total_by_class[c]):
        candidates = [it for it in items if it["stem"] not in assignment and it["counts"].get(cls, 0) > 0]
        rng.shuffle(candidates)
        for it in candidates:
            if target[cls]["val"] - running["val"][cls] > 0:
                split = "val"
            elif target[cls]["test"] - running["test"][cls] > 0:
                split = "test"
            else:
                split = "train"
            assignment[it["stem"]] = split
            for c, n in it["counts"].items():
                running[split][c] += n

    leftover = [it for it in items if it["stem"] not in assignment]
    rng.shuffle(leftover)
    n_val, n_test = int(len(leftover) * val_frac), int(len(leftover) * (1 - train_frac - val_frac))
    for i, it in enumerate(leftover):
        assignment[it["stem"]] = "val" if i < n_val else "test" if i < n_val + n_test else "train"

    return {it["stem"]: {"split": assignment[it["stem"]], "image_path": it["image_path"], "label_path": it["label_path"]} for it in items}


def build(root: Path, out_dir: Path, class_mode: str = "agnostic") -> list[dict]:
    names = read_yolo_names(root / "data.yaml")
    split_info = stratified_split(root, names)
    manifest_rows: list[dict] = []

    for stem, info in split_info.items():
        out_split, image_path, label_path = info["split"], info["image_path"], info["label_path"]
        out_images = out_dir / "images" / out_split
        out_labels = out_dir / "labels" / out_split
        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)

        shutil.copy2(image_path, out_images / image_path.name)

        lines = [ln.strip() for ln in label_path.read_text().splitlines() if ln.strip()]
        out_lines = []
        for idx, line in enumerate(lines):
            parts = line.split()
            if len(parts) != 5:
                continue
            cls_id, cx, cy, w, h = int(parts[0]), *parts[1:]

            raw_class = names.get(cls_id, str(cls_id))
            sca_category = to_sca_category(raw_class) or ""

            if class_mode == "multiclass":
                # Unresolved severity or reserved-only class has no valid
                # class_id — box dropped from the label file (image and
                # manifest row are unaffected, see module docstring).
                if sca_category in TRAINABLE_CLASS_ID:
                    out_lines.append(f"{TRAINABLE_CLASS_ID[sca_category]} {cx} {cy} {w} {h}")
            else:
                out_lines.append(f"0 {cx} {cy} {w} {h}")
            crop_id = f"real_{stem}_{idx}"
            manifest_rows.append(
                {
                    "crop_id": crop_id,
                    "sample_id": stem,
                    "tile_id": "real_single",
                    "bbox_x": cx,
                    "bbox_y": cy,
                    "bbox_w": w,
                    "bbox_h": h,
                    "sca_category": sca_category,
                    "sca_class_group": sca_class_group(sca_category),
                    "binary_label": "" if not sca_category else ("good" if sca_category == "good" else "bad"),
                    "labeler_id": "coffee-bean-defect.v3i_import",
                    "split": out_split,
                    "source": "real",
                    "source_dataset": root.name,
                }
            )

        (out_labels / f"{stem}.txt").write_text("\n".join(out_lines), encoding="utf-8")

    return manifest_rows


def write_data_yaml(out_dir: Path, class_mode: str = "agnostic") -> None:
    if class_mode == "multiclass":
        names_lines = "\n".join(f"  {v}: {k}" for k, v in sorted(TRAINABLE_CLASS_ID.items(), key=lambda kv: kv[1]))
    else:
        names_lines = "  0: object"
    (out_dir / "data.yaml").write_text(
        f"path: {out_dir.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names_lines}\n",
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--class-mode", choices=["agnostic", "multiclass"], default="agnostic")
    args = ap.parse_args()

    rows = build(args.root, args.out, args.class_mode)
    write_data_yaml(args.out, args.class_mode)

    manifest_path = args.out / "real_manifest.csv"
    fieldnames = [
        "crop_id", "sample_id", "tile_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
        "sca_category", "sca_class_group", "binary_label", "labeler_id", "split", "source", "source_dataset",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    by_split: dict[str, int] = {}
    for r in rows:
        by_split[r["split"]] = by_split.get(r["split"], 0) + 1
    print(f"Wrote {len(rows)} real instances -> {args.out} ({by_split})")


if __name__ == "__main__":
    main()
