"""Model loading and the detect -> crop -> classify -> aggregate pipeline.

Two independently-loaded models, callable on their own (see __main__ below) or
through the FastAPI app in main.py:
  - detector: artifacts/models/detector/one_class/yolov8n_optiong_coco_baseline_best.pt (class-agnostic
    bean localization, Option G per 1_planning/design/ADR-001-classification-method-comparison.md)
  - classifier: artifacts/models/classifier/mobilenetv3_small_best.pt (17-class SCA category,
    collapsed to good/bad -- good == sca_category "good", bad == everything else,
    including foreign_matter_other, per the same rule used throughout
    4_evaluation/classifier/1_test_classifier.ipynb)

No OOD/anomaly gate here (1_planning/design/MODEL_DEV_PLAN.md step 7) -- deferred per current
scope. A genuinely novel foreign-matter type gets forced into whichever trained
class the classifier finds closest, same caveat 4_evaluation/classifier/2_calibrate_classifier.ipynb
already documented.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import mobilenet_v3_small
from ultralytics import YOLO

# On a fractional-vCPU host (e.g. Render free's 0.1 vCPU), both torch and
# OpenCV default to sizing their internal thread pools off the *host
# machine's* visible core count, not the tiny slice the container actually
# gets -- causing severe scheduling contention that made even a small,
# 259ms-on-a-real-core image time out entirely in production. The Dockerfile
# sets the OMP/MKL/OPENBLAS env vars for torch's backend; OpenCV has its own
# separate thread pool those don't touch, so it's pinned here explicitly too.
torch.set_num_threads(1)
cv2.setNumThreads(1)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DETECTOR_CKPT = PROJECT_ROOT / "artifacts" / "models" / "live" / "yolov8n_optiong_realfactory_manual_v1_best.pt"
CLASSIFIER_CKPT = PROJECT_ROOT / "artifacts" / "models" / "live" / "mobilenetv3_small_realft_v4_best.pt"
CLASSIFIER_CLASSES_PATH = PROJECT_ROOT / "artifacts" / "models" / "live" / "mobilenetv3_small_classes.json"

DETECTOR_CONF = 0.25
CLASSIFIER_INPUT_SIZE = 96
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# One forward pass per sub-batch of crops instead of one call per bean --
# classify_crop() in a Python loop was the dominant cost end to end (see
# 4_evaluation/pipeline/2_benchmark_speed.ipynb: ~13ms/crop, ~650ms of ~700ms total on a
# 50-bean image), and on a fractional-CPU cloud tier it was slow enough to
# blow past the platform's request timeout entirely (reproduced: 502 after
# 63s on Render free's 0.1 vCPU). Capped rather than one giant batch so a
# very dense tray (some real ones hit 200+ beans) doesn't spike memory --
# 32 crops at 96x96x3 float32 is ~3.5MB, negligible either way.
CLASSIFIER_BATCH_SIZE = 32

# Calibrated on real_factory_holdout.csv (4_evaluation/classifier/2_calibrate_classifier.ipynb) --
# 17-way argmax is a weak binary rule (a bean can win "good" at ~15% absolute
# probability if that's still the single highest of 17 spread-out classes).
# Deciding good/bad directly off P(good) against this threshold instead measurably
# improves binary accuracy (0.8628 -> 0.8664 on the holdout) at no retraining cost.
GOOD_PROBABILITY_THRESHOLD = 0.60

# Binary only -- box color reflects good/bad, not the 17-way sca_category. Matches
# the frontend's --color-good/--color-bad tokens (RGB #166534 / #b91c1c) so the
# annotated image and the on-page stat colors agree.
BINARY_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "good": (52, 101, 22),
    "bad": (28, 28, 185),
}


def draw_annotated_image(bgr: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Returns a copy of bgr with a colored box + good/bad label per detection.

    Dense images can have 100+ overlapping beans -- filled label backgrounds and
    the confidence number made those unreadable (boxes/text stacked on top of each
    other, obscuring beans). Boxes are thin outlines only, labels are short
    ("good"/"bad", no confidence number) drawn as black-stroked colored text with
    no background fill, so text stays legible without blocking what's under it.
    """
    out = bgr.copy()
    short_side = min(out.shape[:2])
    thickness = 1 if short_side < 1200 else 2
    font_scale = max(0.32, short_side / 2200)
    for det in detections:
        x0, y0, x1, y1 = (int(round(v)) for v in det["bbox"])
        color = BINARY_COLORS_BGR[det["binary_label"]]
        cv2.rectangle(out, (x0, y0), (x1, y1), color, thickness)
        label = det["binary_label"]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty = max(y0 - 3, th + 1)
        tx = x0
        # Black outline stroke first, then the class color on top -- keeps text
        # legible against both the pale bean background and other overlapping boxes
        # without needing an opaque fill rectangle that would hide beans underneath.
        cv2.putText(out, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)
    return out


def encode_jpeg_base64(bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ModelError("failed to encode annotated image")
    return base64.b64encode(buf).decode("ascii")


def letterbox_square(img: np.ndarray, size: int, pad_color=(255, 255, 255)) -> np.ndarray:
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), pad_color, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


class ModelError(RuntimeError):
    """Wraps failures from either model so the API layer can return a clean 500."""


class BeanPipeline:
    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        if device == "cuda" and self.device.type == "cpu":
            print("WARNING: CUDA requested but not available, falling back to CPU.")

        for p in (DETECTOR_CKPT, CLASSIFIER_CKPT, CLASSIFIER_CLASSES_PATH):
            if not p.exists():
                raise ModelError(f"missing checkpoint/asset: {p}")

        try:
            self.detector = YOLO(str(DETECTOR_CKPT))
        except Exception as e:
            raise ModelError(f"failed to load detector: {e}") from e

        self.classes = json.loads(CLASSIFIER_CLASSES_PATH.read_text())
        self.good_idx = self.classes.index("good")
        try:
            self.classifier = mobilenet_v3_small(weights=None)
            in_features = self.classifier.classifier[-1].in_features
            self.classifier.classifier[-1] = nn.Linear(in_features, len(self.classes))
            self.classifier.load_state_dict(torch.load(CLASSIFIER_CKPT, map_location=self.device))
            self.classifier.to(self.device).eval()
        except Exception as e:
            raise ModelError(f"failed to load classifier: {e}") from e

        self.eval_tf = T.Compose([T.ToPILImage(), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        print(f"BeanPipeline ready on {self.device} -- detector={DETECTOR_CKPT.name}, classifier={CLASSIFIER_CKPT.name}")

    def detect(self, bgr: np.ndarray) -> list[dict]:
        """Returns a list of {bbox: [x0,y0,x1,y1], confidence: float} in pixel coords."""
        try:
            result = self.detector.predict(bgr, conf=DETECTOR_CONF, verbose=False, device=self.device.type)[0]
        except Exception as e:
            raise ModelError(f"detector inference failed: {e}") from e

        boxes = []
        for xyxy, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
            boxes.append({"bbox": [float(v) for v in xyxy], "confidence": float(conf)})
        return boxes

    def classify_crops(self, bgr_crops: list[np.ndarray]) -> list[dict]:
        """Batched version of classify_crop -- one forward pass per sub-batch
        of CLASSIFIER_BATCH_SIZE instead of one pass per crop. Returns results
        in the same order as the input crops. Empty input is a valid no-op."""
        if not bgr_crops:
            return []

        results = []
        for start in range(0, len(bgr_crops), CLASSIFIER_BATCH_SIZE):
            batch = bgr_crops[start : start + CLASSIFIER_BATCH_SIZE]
            tensors = []
            for crop in batch:
                square = letterbox_square(crop, CLASSIFIER_INPUT_SIZE)
                rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
                tensors.append(self.eval_tf(rgb))
            stacked = torch.stack(tensors).to(self.device)
            try:
                with torch.no_grad():
                    logits = self.classifier(stacked)
                    probs = torch.softmax(logits, dim=1)
            except Exception as e:
                raise ModelError(f"classifier inference failed: {e}") from e
            for row in probs:
                idx = int(row.argmax())
                sca_category = self.classes[idx]
                p_good = float(row[self.good_idx])
                results.append({
                    "sca_category": sca_category,
                    "confidence": float(row[idx]),
                    "binary_label": "good" if p_good >= GOOD_PROBABILITY_THRESHOLD else "bad",
                })
        return results

    def classify_crop(self, bgr_crop: np.ndarray) -> dict:
        """Returns {sca_category, confidence, binary_label} for one cropped
        bean. Thin single-crop wrapper over classify_crops -- kept for the
        dev/eval scripts that classify one crop at a time; predict_image()
        below uses the batched path directly."""
        return self.classify_crops([bgr_crop])[0]

    def predict_image(self, bgr: np.ndarray) -> dict:
        """Full pipeline on one already-decoded image. Empty detections is a
        valid result (bean_count=0), not an error."""
        detections = self.detect(bgr)
        h, w = bgr.shape[:2]

        valid_dets, crops = [], []
        for det in detections:
            x0, y0, x1, y1 = (int(round(v)) for v in det["bbox"])
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            if x1 <= x0 or y1 <= y0:
                continue  # degenerate box, skip rather than crash
            valid_dets.append(det)
            crops.append(bgr[y0:y1, x0:x1])

        cls_results = self.classify_crops(crops)

        results = []
        good_count = bad_count = 0
        for det, cls in zip(valid_dets, cls_results):
            if cls["binary_label"] == "good":
                good_count += 1
            else:
                bad_count += 1
            results.append(
                {
                    "bbox": det["bbox"],
                    "detector_confidence": det["confidence"],
                    "sca_category": cls["sca_category"],
                    "classifier_confidence": cls["confidence"],
                    "binary_label": cls["binary_label"],
                }
            )

        bean_count = len(results)
        annotated = draw_annotated_image(bgr, results)
        return {
            "bean_count": bean_count,
            "good_count": good_count,
            "bad_count": bad_count,
            "good_bad_ratio": (good_count / bad_count) if bad_count > 0 else None,
            "good_percentage": (good_count / bean_count * 100) if bean_count > 0 else None,
            "detections": results,
            "annotated_image_base64": encode_jpeg_base64(annotated),
        }


_pipeline: BeanPipeline | None = None


def get_pipeline(device: str = "cuda") -> BeanPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = BeanPipeline(device=device)
    return _pipeline


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("usage: python inference.py <image_path>")
        sys.exit(1)
    img = cv2.imread(sys.argv[1])
    if img is None:
        print(f"could not read image: {sys.argv[1]}")
        sys.exit(1)
    pipeline = get_pipeline()
    out = pipeline.predict_image(img)
    skip = {"detections", "annotated_image_base64"}
    print(json.dumps({k: v for k, v in out.items() if k not in skip}, indent=2))
    print(f"{len(out['detections'])} detections, {len(out['annotated_image_base64'])} chars of base64 image (omitted here for brevity)")
