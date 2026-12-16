"""Self-contained coffee bean detect+classify inference -- weights only.

No dependency on this repo's src/ package or dataset -- only needs the two
checkpoint files (+ the classifier's classes.json) plus the packages listed in
5_deployment/guides/RUN_MODELS.md. Copy this file and the three weight/label files anywhere,
on any OS or GPU (or no GPU), and it runs standalone.

Usage:
  python standalone_inference.py \
    --detector yolov8n_optiong_realfactory_v4_best.pt \
    --classifier mobilenetv3_small_realft_v4_best.pt \
    --classes mobilenetv3_small_classes.json \
    --image tray.jpg \
    --out annotated.jpg

See 5_deployment/guides/RUN_MODELS.md for setup (installing torch for your OS/GPU, which
checkpoint pair to use, HEIC support, troubleshooting).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import mobilenet_v3_small
from ultralytics import YOLO

DETECTOR_CONF = 0.25
CLASSIFIER_INPUT_SIZE = 96
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
GOOD_PROBABILITY_THRESHOLD = 0.60  # see 5_deployment/guides/RUN_MODELS.md -- calibrated decision threshold, not a magic number

BINARY_COLORS_BGR = {"good": (52, 101, 22), "bad": (28, 28, 185)}


def pick_device(requested: str | None = None) -> torch.device:
    """cuda (NVIDIA) > mps (Apple Silicon) > cpu, unless the caller pins one."""
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def letterbox_square(img: np.ndarray, size: int, pad_color=(255, 255, 255)) -> np.ndarray:
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), pad_color, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def draw_annotated_image(bgr: np.ndarray, detections: list[dict]) -> np.ndarray:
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
        cv2.putText(out, label, (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)
    return out


class BeanPipeline:
    def __init__(self, detector_ckpt: str, classifier_ckpt: str, classes_path: str, device: torch.device):
        self.device = device
        self.detector = YOLO(detector_ckpt)

        self.classes = json.loads(Path(classes_path).read_text())
        self.good_idx = self.classes.index("good")
        self.classifier = mobilenet_v3_small(weights=None)
        in_features = self.classifier.classifier[-1].in_features
        self.classifier.classifier[-1] = nn.Linear(in_features, len(self.classes))
        state = torch.load(classifier_ckpt, map_location=device)
        self.classifier.load_state_dict(state)
        self.classifier.to(device).eval()

        self.eval_tf = T.Compose([T.ToPILImage(), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        print(f"Loaded on {device}: detector={Path(detector_ckpt).name}  "
              f"classifier={Path(classifier_ckpt).name} ({len(self.classes)} classes)")

    def detect(self, bgr: np.ndarray) -> list[dict]:
        result = self.detector.predict(bgr, conf=DETECTOR_CONF, verbose=False, device=self._yolo_device())[0]
        return [{"bbox": [float(v) for v in xyxy], "confidence": float(conf)}
                for xyxy, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy())]

    def _yolo_device(self):
        # Ultralytics wants "cpu", an int GPU index, or "mps" -- not a torch.device object.
        if self.device.type == "cuda":
            return 0
        return self.device.type

    def classify_crop(self, bgr_crop: np.ndarray) -> dict:
        square = letterbox_square(bgr_crop, CLASSIFIER_INPUT_SIZE)
        rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
        tensor = self.eval_tf(rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.classifier(tensor), dim=1)[0]
        idx = int(probs.argmax())
        p_good = float(probs[self.good_idx])
        return {
            "sca_category": self.classes[idx],
            "confidence": float(probs[idx]),
            "binary_label": "good" if p_good >= GOOD_PROBABILITY_THRESHOLD else "bad",
        }

    def predict_image(self, bgr: np.ndarray) -> dict:
        h, w = bgr.shape[:2]
        results = []
        good_count = bad_count = 0
        for det in self.detect(bgr):
            x0, y0, x1, y1 = (int(round(v)) for v in det["bbox"])
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            cls = self.classify_crop(bgr[y0:y1, x0:x1])
            if cls["binary_label"] == "good":
                good_count += 1
            else:
                bad_count += 1
            results.append({"bbox": det["bbox"], "detector_confidence": det["confidence"], **cls})
        return {
            "bean_count": len(results), "good_count": good_count, "bad_count": bad_count,
            "good_bad_ratio": (good_count / bad_count) if bad_count else None,
            "good_percentage": (good_count / len(results) * 100) if results else None,
            "detections": results,
        }


def load_image(path: str) -> np.ndarray:
    suffix = Path(path).suffix.lower()
    if suffix in (".heic", ".heif"):
        import pillow_heif
        from PIL import Image
        pillow_heif.register_heif_opener()
        return cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"could not read image: {path}")
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", required=True, help="detector .pt checkpoint")
    ap.add_argument("--classifier", required=True, help="classifier .pt checkpoint")
    ap.add_argument("--classes", required=True, help="classifier's matching classes.json")
    ap.add_argument("--image", required=True, help="image to run on (jpg/png/bmp/heic)")
    ap.add_argument("--out", default="annotated.jpg", help="where to save the annotated output")
    ap.add_argument("--device", default=None, help="force a device: cuda, mps, or cpu (default: auto-pick)")
    args = ap.parse_args()

    device = pick_device(args.device)
    pipeline = BeanPipeline(args.detector, args.classifier, args.classes, device)
    bgr = load_image(args.image)
    result = pipeline.predict_image(bgr)

    print(f"beans={result['bean_count']}  good={result['good_count']}  bad={result['bad_count']}  "
          f"good%={result['good_percentage']:.1f}" if result["bean_count"] else "no beans detected")

    annotated = draw_annotated_image(bgr, result["detections"])
    cv2.imwrite(args.out, annotated)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
