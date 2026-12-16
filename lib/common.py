"""Shared helpers for the synthetic detector-data pipeline (extractor + compositor).

See 1_planning/design/MODEL_DEV_PLAN.md step 1.6 for the rules these scripts implement:
train-only, provenance-tagged, scale-matched, deliberately-touching synthetic scenes.
"""
from __future__ import annotations

import csv
import random
import re
from pathlib import Path

import cv2
import numpy as np


def eval_holdout_split(image_paths: list[Path], eval_frac: float = 0.2, seed: int = 0) -> tuple[list[Path], list[Path]]:
    """Deterministic (pool, eval) split of a class's image list. Sort first so the
    split doesn't depend on filesystem iteration order, then a seeded shuffle —
    same input list always produces the same split. Used to carve real eval
    coverage out of plain single-bean datasets (Classification_1/2) that would
    otherwise go 100% into the paste-crop pool with zero held out — see
    2_data/detector/1_build_detector_dataset.ipynb. Pool-building and eval-building MUST call
    this with the same eval_frac/seed or the same image ends up in both."""
    paths = sorted(image_paths)
    rng = random.Random(seed)
    rng.shuffle(paths)
    n_eval = max(1, round(len(paths) * eval_frac)) if paths else 0
    return paths[n_eval:], paths[:n_eval]

# Raw dataset class/folder name -> unified sca_category.
# None = usable for detector training (class-agnostic) but excluded from
# classifier pools because severity/sub-type can't be resolved without manual review.
CLASS_MAP = {
    # Classification_1 (merges applied per project decisions)
    "broken": "broken_chipped",
    "cut": "broken_chipped",
    "dry cherry": "dried_cherry_pod",
    "fade": "floater",
    "floater": "floater",
    "full black": "full_black",
    "full sour": "full_sour",
    "fungus damange": "fungus_damaged",
    "fungus damaged": "fungus_damaged",
    "husk": "hull_husk_fragment",
    "immature": "immature_quaker",
    "parchment": "parchment",
    "partial black": "partial_black",
    "partial sour": "partial_sour",
    "severe insect damange": "severe_insect_damage",
    "severe insect damage": "severe_insect_damage",
    "shell": "shell",
    "slight insect damage": "slight_insect_damage",
    "withered": "withered",
    # Classification_2
    "green": "good",
    # coffee-bean-defect.v3i
    "black": None,  # full vs partial unresolved, no hand-review available
    "broken ": "broken_chipped",
    "foreign": "foreign_matter_other",
    "fraghusk": "hull_husk_fragment",
    "infested": None,  # severe vs slight unresolved
    "sour": None,  # full vs partial unresolved
    # Synthetic_Green.v1i
    "good green bean": "good",
    "bad green bean": None,  # coarse binary, not a real sca_category
}


def normalize_class_name(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.strip().lower())


# Self-map every resolved target category too, so passing an already-resolved
# sca_category (e.g. a --class-name override) works the same as a raw source name.
for _cat in list(CLASS_MAP.values()):
    if _cat and _cat not in CLASS_MAP:
        CLASS_MAP[_cat] = _cat


def to_sca_category(raw_class_name: str) -> str | None:
    return CLASS_MAP.get(normalize_class_name(raw_class_name))


# Every resolvable target category — lets callers check "is this string already
# a resolved sca_category" (e.g. a pool bucket name) as opposed to a raw class name.
KNOWN_SCA_CATEGORIES = {v for v in CLASS_MAP.values() if v}

# Fixed classifier label encoding (Stage B, MODEL_DEV_PLAN.md step 5) — the single
# source of truth for sca_category -> int. Order: good, Category 1 (5, zero-tolerance),
# Category 2 (10, ratio-weighted), foreign_matter_other, then one truly reserved slot.
# 17 IDs (0-16) are real trainable classes, including foreign_matter_other — it's
# generic (no stone/stick sub-type yet) but still a resolved, correctly-labeled class
# with real data behind it (coffee-bean-defect's "foreign", 1342 real instances) —
# don't confuse "coarse" with "unusable". Only id 17 (anomaly_unclassified) is never
# a training label — it's OOD-gate output, assigned by a human after the fact, and
# has no ground-truth instances by construction. Unresolved classes (black/infested/
# sour severity, bad_green_bean) have no entry here at all — they don't get an ID,
# they get excluded from any multi-class label (see build_real_detector_split.py /
# compositor.py --class-mode multiclass).
# Never renumber an existing entry — append new classes at the end, or every already-
# trained checkpoint's output layer silently means something different.
CLASS_ID = {
    "good": 0,
    "full_black": 1,
    "full_sour": 2,
    "dried_cherry_pod": 3,
    "fungus_damaged": 4,
    "severe_insect_damage": 5,
    "partial_black": 6,
    "partial_sour": 7,
    "parchment": 8,
    "floater": 9,
    "immature_quaker": 10,
    "withered": 11,
    "shell": 12,
    "broken_chipped": 13,
    "hull_husk_fragment": 14,
    "slight_insect_damage": 15,
    "foreign_matter_other": 16,  # trainable — generic-only (no sub-type), NOT excluded, see comment above
    "anomaly_unclassified": 17,  # reserved — never assigned as a training label, OOD-gate only
}
ID_TO_CLASS = {v: k for k, v in CLASS_ID.items()}

# Never appears as a ground-truth label — OOD-gate output only. Multi-class YOLO
# training (Option B) uses this to build its `names:` dict and to exclude any
# instance whose sca_category isn't a real trainable class.
NEVER_TRAINED_CLASSES = {"anomaly_unclassified"}
TRAINABLE_CLASS_ID = {k: v for k, v in CLASS_ID.items() if k not in NEVER_TRAINED_CLASSES}

CATEGORY_1 = {"full_black", "full_sour", "dried_cherry_pod", "fungus_damaged", "severe_insect_damage"}


def sca_class_group(sca_category: str) -> str:
    """good / category_1 / category_2 / foreign_matter / "" (unresolved) — used
    for full-defect-equivalent weighting and grouped reporting. Single source of
    truth: build_real_detector_split.py, compositor.py, and build_singlebean_eval.py
    all import this rather than keeping their own copy."""
    if not sca_category:
        return ""
    if sca_category == "good":
        return "good"
    if sca_category in CATEGORY_1:
        return "category_1"
    if sca_category.startswith("foreign_matter"):
        return "foreign_matter"
    return "category_2"


def read_yolo_names(data_yaml_path: Path) -> dict[int, str]:
    """Minimal data.yaml `names` parser — avoids a PyYAML dependency for one field."""
    text = data_yaml_path.read_text(encoding="utf-8")
    m = re.search(r"names:\s*\[(.*?)\]", text, re.S)
    if m:
        items = [s.strip().strip("'\"") for s in m.group(1).split(",")]
        return dict(enumerate(items))
    names: dict[int, str] = {}
    in_block = False
    for line in text.splitlines():
        if re.match(r"^names:\s*$", line):
            in_block = True
            continue
        if in_block:
            mm = re.match(r"^\s*(\d+):\s*(.+)$", line)
            if mm:
                names[int(mm.group(1))] = mm.group(2).strip().strip("'\"")
            elif line.strip() and not line.startswith((" ", "\t")):
                break
    return names


def grabcut_alpha(bgr: np.ndarray, fg_rect: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Foreground alpha mask (0-255) for one bean crop via GrabCut.

    fg_rect: probable-foreground rectangle in (x, y, w, h), pixel coords, relative
    to `bgr`. If None, assumes the bean fills most of the frame (single-bean crop)
    and seeds from a centered rect covering 80% of the image.
    """
    h, w = bgr.shape[:2]
    if fg_rect is None:
        margin_x, margin_y = int(w * 0.1), int(h * 0.1)
        fg_rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, mask, fg_rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        # Degenerate rect (too small) — fall back to "everything is foreground".
        return np.full((h, w), 255, np.uint8)

    alpha = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # Keep only the largest connected component — drops grabcut speckle/noise
    # so the paste mask is one clean bean silhouette.
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(alpha, connectivity=8)
    if n_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        alpha = np.where(labels == largest, 255, 0).astype(np.uint8)

    # Feather edges so pasted crops don't show a hard cutout seam.
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
    return alpha


def bgr_to_rgba(bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = alpha
    return rgba


def alpha_content_bbox(alpha: np.ndarray, pad: int = 2) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of an alpha mask's non-transparent region, in the mask's
    own coordinate frame — unlike crop_to_content, doesn't crop anything, so this
    is what a caller needs when the bbox has to stay relative to the original
    full image (e.g. deriving a detector label for a single-bean photo)."""
    ys, xs = np.where(alpha > 10)
    if len(xs) == 0:
        return None
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, alpha.shape[1] - 1)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, alpha.shape[0] - 1)
    return x0, y0, x1, y1


def crop_to_content(rgba: np.ndarray, pad: int = 2) -> np.ndarray:
    """Trim an RGBA image down to its non-transparent bounding box."""
    box = alpha_content_bbox(rgba[:, :, 3], pad)
    if box is None:
        return rgba
    x0, y0, x1, y1 = box
    return rgba[y0 : y1 + 1, x0 : x1 + 1]


POOL_MANIFEST_FIELDS = [
    "pool_crop_id",
    "source_dataset",
    "source_image",
    "raw_class_name",
    "sca_category",
    "px_w",
    "px_h",
]


def write_pool_manifest_rows(csv_path: Path, rows: list[dict]) -> None:
    is_new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=POOL_MANIFEST_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)
