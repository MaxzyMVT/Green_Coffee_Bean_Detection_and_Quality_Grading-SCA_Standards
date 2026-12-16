"""Generate the two detector training configs for the Stage A ablation
(1_planning/design/MODEL_DEV_PLAN.md step 3-4): real-only vs real+synthetic, evaluated on
the same real-only val/test.

Doesn't copy/merge image files — YOLO accepts a .txt file of image paths as
`train:` and resolves each image's label by swapping the last `images/` path
segment for `labels/`, so real and synthetic can stay in their own folders
(data/processed/detector/real/, data/synthetic/detector_scenes/) and still
train as one combined set.

--class-mode must match how --real-dir/--synthetic-dir were built (agnostic:
single `0: object` class, Option G; multiclass: real CLASS_ID names, Option B)
— it only controls the `names:` dict written here, not the label files
themselves, so passing the wrong mode produces a yaml whose names don't match
what's actually in the label files.

Usage:
    python build_detector_yaml.py \
        --real-dir data/processed/detector/real \
        --synthetic-dir data/synthetic/detector_scenes \
        --out-dir data/processed/detector
    python build_detector_yaml.py \
        --real-dir data/processed/detector_multiclass/real \
        --synthetic-dir data/synthetic/detector_scenes_multiclass \
        --out-dir data/processed/detector_multiclass --class-mode multiclass
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from common import TRAINABLE_CLASS_ID  # noqa: E402


def list_images(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        return []
    return sorted(p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def write_list(paths: list[Path], out_path: Path) -> None:
    out_path.write_text("\n".join(p.resolve().as_posix() for p in paths), encoding="utf-8")


def write_yaml(out_path: Path, train_list: Path, real_dir: Path, class_mode: str = "agnostic") -> None:
    if class_mode == "multiclass":
        names_lines = "\n".join(f"  {v}: {k}" for k, v in sorted(TRAINABLE_CLASS_ID.items(), key=lambda kv: kv[1]))
    else:
        names_lines = "  0: object"
    out_path.write_text(
        "train: {}\nval: {}\ntest: {}\nnames:\n{}\n".format(
            train_list.resolve().as_posix(),
            (real_dir / "images" / "val").resolve().as_posix(),
            (real_dir / "images" / "test").resolve().as_posix(),
            names_lines,
        ),
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real-dir", required=True, type=Path)
    ap.add_argument("--synthetic-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--class-mode", choices=["agnostic", "multiclass"], default="agnostic")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    real_train = list_images(args.real_dir / "images" / "train")
    synthetic_train = list_images(args.synthetic_dir / "images" / "train")

    real_only_list = args.out_dir / "train_real_only.txt"
    combined_list = args.out_dir / "train_real_synthetic.txt"
    write_list(real_train, real_only_list)
    write_list(real_train + synthetic_train, combined_list)

    write_yaml(args.out_dir / "data_real_only.yaml", real_only_list, args.real_dir, args.class_mode)
    write_yaml(args.out_dir / "data_real_synthetic.yaml", combined_list, args.real_dir, args.class_mode)

    val_n = len(list_images(args.real_dir / "images" / "val"))
    test_n = len(list_images(args.real_dir / "images" / "test"))
    print(f"real train: {len(real_train)}, synthetic train: {len(synthetic_train)}, real val: {val_n}, real test: {test_n}")
    print(f"wrote {args.out_dir / 'data_real_only.yaml'}")
    print(f"wrote {args.out_dir / 'data_real_synthetic.yaml'}")


if __name__ == "__main__":
    main()
