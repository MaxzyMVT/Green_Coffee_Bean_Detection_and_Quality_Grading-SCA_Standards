"""One-time alpha-extraction cache for plain single-bean datasets (Classification_1,
Classification_2/Green) so the compositor doesn't re-run GrabCut on the same file
every time it's sampled across hundreds of synthetic scenes.

Output shape matches extract_crops.py's pool format (per-class folders of RGBA PNGs
+ pool_manifest.csv) so both feed the compositor identically.

All pools share one output root — organized by SCA class only, no per-dataset
folder. Multiple calls with the same --out merge automatically.

Usage:
    python prep_plain_pool.py --root "../../data/external/Classification_1" --out ../../data/synthetic/pools
    python prep_plain_pool.py --root "../../data/external/Classification_2(have rosated use green only)/train/Green" --out ../../data/synthetic/pools \
        --class-name good --id-tag classification_2_train_green --source-dataset "Classification_2(have rosated use green only)"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from common import bgr_to_rgba, crop_to_content, grabcut_alpha, to_sca_category, write_pool_manifest_rows

IMG_EXTS = (".jpg", ".jpeg", ".png")


def prep_folder(
    root: Path,
    out_dir: Path,
    class_name_override: str | None,
    limit: int | None,
    id_tag: str | None = None,
    source_dataset: str | None = None,
    include_stems: set[str] | None = None,
) -> int:
    """Writes crops straight into `out_dir/<bucket>/`, no per-source subfolder —
    multiple calls sharing the same `out_dir` merge into one class-organized pool
    (pool_manifest.csv is append-mode, see common.write_pool_manifest_rows).

    `id_tag` must be unique per call when several calls share `out_dir` and could
    otherwise produce the same (root.name, class_dir.name, stem) triple — e.g. a
    train/ and test/ split of the same leaf folder name both called "Green" collide
    on plain `root.name`. `source_dataset` is the human-readable origin recorded in
    the manifest; defaults to `root.name` (fine for a real dataset name like
    "Classification_1", not fine for a bare split-leaf name like "Green").
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    count = 0
    tag = id_tag or root.name
    dataset_label = source_dataset or root.name

    # Two shapes supported: root has class subfolders (Classification_1), or root
    # itself is a single class's folder (Classification_2/train/Green).
    class_dirs = [d for d in root.iterdir() if d.is_dir()] if class_name_override is None else [root]

    for class_dir in class_dirs:
        raw_class = class_name_override or class_dir.name
        sca_category = to_sca_category(raw_class)
        bucket = sca_category or f"unresolved_{raw_class.replace(' ', '_')}"
        out_class_dir = out_dir / bucket
        out_class_dir.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
            if include_stems is not None and img_path.stem not in include_stems:
                continue
            if limit is not None and count >= limit:
                return count
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            alpha = grabcut_alpha(bgr, fg_rect=None)
            rgba = crop_to_content(bgr_to_rgba(bgr, alpha))
            if rgba.shape[0] < 6 or rgba.shape[1] < 6:
                continue

            crop_id = f"{tag}_{class_dir.name}_{img_path.stem}"
            out_path = out_class_dir / f"{crop_id}.png"
            cv2.imwrite(str(out_path), rgba)
            manifest_rows.append(
                {
                    "pool_crop_id": crop_id,
                    "source_dataset": dataset_label,
                    "source_image": img_path.name,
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--class-name", default=None, help="Set if --root is already a single class's folder (no subfolders)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--id-tag", default=None, help="Unique crop-id prefix for this call — required when --out is shared and root.name alone wouldn't be unique (e.g. two 'Green' leaf folders)")
    ap.add_argument("--source-dataset", default=None, help="Human-readable origin recorded per crop; defaults to root.name")
    args = ap.parse_args()

    n = prep_folder(args.root, args.out, args.class_name, args.limit, args.id_tag, args.source_dataset)
    print(f"Prepped {n} crops from {args.root} -> {args.out}")


if __name__ == "__main__":
    main()
