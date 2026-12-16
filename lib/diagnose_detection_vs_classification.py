"""Splits recall failure into two root causes: did the model fail to find the
object at all (localization miss), or did it find something there but label
it wrong (classification miss)? Ultralytics' own recall conflates both into
one number — this separates them, per-class, plus which classes get confused
with which, so a low score can actually be optimized against instead of just
observed.

Matching is single-pass greedy, class-agnostic first: predictions sorted by
confidence, each claims the highest-IoU unclaimed ground-truth box regardless
of predicted class (standard COCO-style one-to-one assignment — a prediction
can only claim one GT box, a GT box can only be claimed once). Whether that
claim's predicted class matches the GT's class is checked *after* the claim,
not before — this is what lets "found it, wrong label" be distinguished from
"never found it."

Importable (3_training/detector/1_train_detector.ipynb and 4_evaluation/detector/1_test_detector.ipynb
call diagnose() per model) or
standalone:

    python diagnose_detection_vs_classification.py artifacts/models/detector/multiclass/yolov8n_best.pt
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

from common import CLASS_ID, ID_TO_CLASS  # noqa: E402

IOU_THRESH = 0.5
CONF_THRESH = 0.25


def load_gt(real_dir: Path, split: str = "test") -> dict[str, list[dict]]:
    rows = list(csv.DictReader(open(real_dir / "real_manifest.csv")))
    by_image: dict[str, list[dict]] = {}
    for r in rows:
        if r["split"] != split or r["sca_category"] not in CLASS_ID:
            continue
        by_image.setdefault(r["sample_id"], []).append(
            {"class_id": CLASS_ID[r["sca_category"]], "box": tuple(float(r[f"bbox_{k}"]) for k in "xywh")}
        )
    return by_image


def _to_corners(b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x, y, w, h = b
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = _to_corners(a)
    bx0, by0, bx1, by1 = _to_corners(b)
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    area_a, area_b = (ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def diagnose(ckpt_path: str, real_dir: Path, split: str = "test", conf: float = CONF_THRESH) -> dict:
    from ultralytics import YOLO

    gt_by_image = load_gt(real_dir, split)
    model = YOLO(ckpt_path)
    images_dir = real_dir / "images" / split

    overall = Counter()  # pure_miss, wrong_class, correct
    per_class = {c: Counter() for c in CLASS_ID.values()}
    confusions: dict[int, Counter] = {c: Counter() for c in CLASS_ID.values()}  # true_class -> {predicted_class: n}

    for img_key, gts in gt_by_image.items():
        img_path = next((images_dir / f"{img_key}{ext}" for ext in (".jpg", ".jpeg", ".png") if (images_dir / f"{img_key}{ext}").exists()), None)
        if img_path is None:
            continue

        result = model.predict(str(img_path), conf=conf, verbose=False, device=0)[0]
        preds = sorted(
            (
                {"class_id": int(c), "box": tuple(b), "conf": float(cf)}
                for b, c, cf in zip(result.boxes.xywhn.cpu().numpy(), result.boxes.cls.cpu().numpy(), result.boxes.conf.cpu().numpy())
            ),
            key=lambda p: -p["conf"],
        )

        claimed_gt = [False] * len(gts)
        for p in preds:
            best_i, best_iou = -1, IOU_THRESH
            for i, gt in enumerate(gts):
                if claimed_gt[i]:
                    continue
                iou_val = _iou(p["box"], gt["box"])
                if iou_val >= best_iou:
                    best_i, best_iou = i, iou_val
            if best_i == -1:
                continue  # this prediction matched nothing — doesn't affect recall diagnostics (that's a precision/FP concern)
            claimed_gt[best_i] = True
            gt = gts[best_i]
            if p["class_id"] == gt["class_id"]:
                overall["correct"] += 1
                per_class[gt["class_id"]]["correct"] += 1
            else:
                overall["wrong_class"] += 1
                per_class[gt["class_id"]]["wrong_class"] += 1
                confusions[gt["class_id"]][p["class_id"]] += 1

        for claimed in claimed_gt:
            if not claimed:
                overall["pure_miss"] += 1
        for i, gt in enumerate(gts):
            if not claimed_gt[i]:
                per_class[gt["class_id"]]["pure_miss"] += 1

    total = sum(overall.values())
    per_class_out = {}
    for cid, counts in per_class.items():
        n = sum(counts.values())
        if n == 0:
            continue
        top_confusion = confusions[cid].most_common(1)
        per_class_out[ID_TO_CLASS[cid]] = {
            "n_gt": n,
            "pure_miss": counts["pure_miss"],
            "wrong_class": counts["wrong_class"],
            "correct": counts["correct"],
            "pure_miss_pct": 100 * counts["pure_miss"] / n,
            "wrong_class_pct": 100 * counts["wrong_class"] / n,
            "correct_pct": 100 * counts["correct"] / n,
            "top_confused_with": ID_TO_CLASS[top_confusion[0][0]] if top_confusion else None,
            "top_confused_count": top_confusion[0][1] if top_confusion else 0,
        }

    return {
        "ckpt": ckpt_path,
        "total_gt": total,
        "pure_miss": overall["pure_miss"],
        "wrong_class": overall["wrong_class"],
        "correct": overall["correct"],
        "pure_miss_pct": 100 * overall["pure_miss"] / total if total else 0,
        "wrong_class_pct": 100 * overall["wrong_class"] / total if total else 0,
        "correct_pct": 100 * overall["correct"] / total if total else 0,
        "localization_recall_pct": 100 * (overall["correct"] + overall["wrong_class"]) / total if total else 0,
        "per_class": per_class_out,
    }


def main() -> None:
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "artifacts/models/detector/multiclass/yolov8n_best.pt"
    real_dir = Path("data/processed/detector_multiclass/real")
    d = diagnose(ckpt, real_dir)

    print(f"\n=== {ckpt} on real test set ({d['total_gt']} ground-truth boxes) ===")
    print(f"Never localized (pure miss):     {d['pure_miss']:5d}  ({d['pure_miss_pct']:.1f}%)")
    print(f"Localized, wrong class:          {d['wrong_class']:5d}  ({d['wrong_class_pct']:.1f}%)")
    print(f"Localized, correct class:        {d['correct']:5d}  ({d['correct_pct']:.1f}%)")
    print(f"Localization-only recall: {d['localization_recall_pct']:.1f}%   Full recall: {d['correct_pct']:.1f}%")
    print("\nPer-class (sorted worst full-recall first):")
    for cls, s in sorted(d["per_class"].items(), key=lambda kv: kv[1]["correct_pct"]):
        confused = f" (confused with {s['top_confused_with']} x{s['top_confused_count']})" if s["top_confused_with"] else ""
        print(f"  {cls:24} n={s['n_gt']:4d}  miss={s['pure_miss_pct']:5.1f}%  wrong_class={s['wrong_class_pct']:5.1f}%  correct={s['correct_pct']:5.1f}%{confused}")


if __name__ == "__main__":
    main()
