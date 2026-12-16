"""Dataset validation gate — run before every detector training run, not just once.

Implements 1_planning/design/MODEL_DEV_PLAN.md step 2's four checks (leakage, schema, class
balance, box sanity) against the actual manifests/label files this project has
today: real_manifest.csv + synthetic_manifest.csv + YOLO label .txt files, for
either the Option G (agnostic) or Option B (multiclass) detector data tree.

Each check_* function returns a list of violation strings (empty = passed).
Reusable from a script (`python validate_dataset.py ...`) or a notebook
(import the functions directly — see 2_data/detector/2_validate_detector_dataset.ipynb).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from common import TRAINABLE_CLASS_ID  # noqa: E402


def load_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_leakage(real_rows: list[dict]) -> list[str]:
    """No sample_id may appear in more than one split — only meaningful for real
    data (synthetic sample_ids are unique per generated scene already)."""
    seen: dict[str, str] = {}
    violations = []
    for row in real_rows:
        sid, split = row["sample_id"], row["split"]
        if sid in seen and seen[sid] != split:
            violations.append(f"sample_id {sid!r} appears in both split={seen[sid]!r} and split={split!r}")
        seen[sid] = split
    return violations


def check_synthetic_split_rule(synthetic_rows: list[dict]) -> list[str]:
    """Hard rule from step 1.6: every synthetic row must be split=train."""
    return [
        f"crop_id {r['crop_id']!r} has source=synthetic but split={r['split']!r} (must be train)"
        for r in synthetic_rows
        if r.get("source") == "synthetic" and r["split"] != "train"
    ]


def check_schema(rows: list[dict], class_mode: str) -> list[str]:
    """Every non-empty sca_category must be a real, known class. In multiclass
    mode, unresolved (empty sca_category) rows shouldn't exist at all — they
    should have been dropped from the label file at build time (they can still
    have a manifest row; that's fine, only the label-file presence matters,
    checked separately in check_label_class_ids)."""
    violations = []
    known = set(TRAINABLE_CLASS_ID) | {""}
    for r in rows:
        if r["sca_category"] not in known:
            violations.append(f"crop_id {r['crop_id']!r} has unknown sca_category {r['sca_category']!r}")
    return violations


def check_class_balance(real_rows: list[dict], synthetic_rows: list[dict]) -> tuple[dict, list[str]]:
    """Per-class, per-split instance counts. Flags any confirmed class with zero
    examples in val or test — that class can't be evaluated."""
    counts: dict[str, dict[str, int]] = {}
    for r in real_rows + synthetic_rows:
        cat = r["sca_category"] or "(unresolved)"
        counts.setdefault(cat, {"train": 0, "val": 0, "test": 0})
        counts[cat][r["split"]] = counts[cat].get(r["split"], 0) + 1

    violations = []
    for cat in TRAINABLE_CLASS_ID:
        c = counts.get(cat, {"train": 0, "val": 0, "test": 0})
        if c.get("val", 0) == 0:
            violations.append(f"class {cat!r} has zero val examples — can't be evaluated on val")
        if c.get("test", 0) == 0:
            violations.append(f"class {cat!r} has zero test examples — can't be evaluated on test")
    return counts, violations


def check_box_sanity(labels_dir: Path) -> list[str]:
    """0 < width,height <= 1, well-formed lines, no degenerate boxes."""
    violations = []
    for label_path in sorted(labels_dir.rglob("*.txt")):
        for i, line in enumerate(label_path.read_text().splitlines()):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                violations.append(f"{label_path}:{i+1} malformed line ({len(parts)} fields, expected 5)")
                continue
            try:
                _, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
            except ValueError:
                violations.append(f"{label_path}:{i+1} non-numeric box values")
                continue
            if not (0 < w <= 1 and 0 < h <= 1):
                violations.append(f"{label_path}:{i+1} degenerate box (w={w}, h={h})")
            if not (0 <= cx <= 1 and 0 <= cy <= 1):
                violations.append(f"{label_path}:{i+1} center out of bounds (cx={cx}, cy={cy})")
    return violations


def check_label_class_ids(labels_dir: Path, class_mode: str) -> list[str]:
    """agnostic: every class id must be 0. multiclass: every class id must be a
    real TRAINABLE_CLASS_ID value (0-16) — catches an unresolved/reserved class
    that should have been dropped but wasn't, or an off-by-one in CLASS_ID."""
    valid_ids = {0} if class_mode == "agnostic" else set(TRAINABLE_CLASS_ID.values())
    violations = []
    for label_path in sorted(labels_dir.rglob("*.txt")):
        for i, line in enumerate(label_path.read_text().splitlines()):
            if not line.strip():
                continue
            cls_id = int(line.split()[0])
            if cls_id not in valid_ids:
                violations.append(f"{label_path}:{i+1} class_id {cls_id} not valid for --class-mode {class_mode}")
    return violations


def check_images_exist(real_rows: list[dict], real_images_dir: Path) -> list[str]:
    """Every manifest row's (split, sample_id) has a matching image file on disk."""
    violations = []
    for r in real_rows:
        split_dir = real_images_dir / r["split"]
        if not split_dir.exists():
            continue
        if not any((split_dir / f"{r['sample_id']}{ext}").exists() for ext in (".jpg", ".jpeg", ".png")):
            violations.append(f"sample_id {r['sample_id']!r} (split={r['split']}) has no image file in {split_dir}")
    return list(dict.fromkeys(violations))  # de-dup, preserve order


def run_all(real_dir: Path, synthetic_dir: Path, class_mode: str) -> dict[str, list[str]]:
    real_rows = load_manifest(real_dir / "real_manifest.csv")
    synthetic_rows = load_manifest(synthetic_dir / "synthetic_manifest.csv")
    all_rows = real_rows + synthetic_rows

    results: dict[str, list[str]] = {}
    results["leakage"] = check_leakage(real_rows)
    results["synthetic_split_rule"] = check_synthetic_split_rule(synthetic_rows)
    results["schema"] = check_schema(all_rows, class_mode)
    balance_counts, balance_violations = check_class_balance(real_rows, synthetic_rows)
    results["class_balance"] = balance_violations
    results["box_sanity"] = check_box_sanity(real_dir / "labels") + check_box_sanity(synthetic_dir / "labels")
    results["label_class_ids"] = check_label_class_ids(real_dir / "labels", class_mode) + check_label_class_ids(
        synthetic_dir / "labels", class_mode
    )
    results["images_exist"] = check_images_exist(real_rows, real_dir / "images")
    return results, balance_counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--real-dir", required=True, type=Path)
    ap.add_argument("--synthetic-dir", required=True, type=Path)
    ap.add_argument("--class-mode", choices=["agnostic", "multiclass"], default="agnostic")
    args = ap.parse_args()

    results, _ = run_all(args.real_dir, args.synthetic_dir, args.class_mode)

    total_violations = 0
    for check_name, violations in results.items():
        status = "PASS" if not violations else f"FAIL ({len(violations)})"
        print(f"[{status}] {check_name}")
        for v in violations[:10]:
            print(f"    {v}")
        if len(violations) > 10:
            print(f"    ... and {len(violations) - 10} more")
        total_violations += len(violations)

    if total_violations:
        print(f"\n{total_violations} total violations — do not train on this data until resolved.")
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
