# Local pipeline API — coffee bean count / good-bad grading

Simulation of the future production pipeline, not a production system. Runs locally by default; can be tunneled out (ngrok/cloudflared) for a temporary public demo link — when exposed that way, `/predict` and `/predict/batch` require a shared `X-Api-Key` header and are per-IP rate-limited (20 req/10 min), see `src/backend/main.py`. This is a shared-secret demo gate, not real user auth — don't point anything sensitive at it. See `docs/PROJECT_PLAN.md` / `1_planning/design/MODEL_DEV_PLAN.md` for the broader project; this doc covers only the API + frontend built to exercise the trained models end-to-end.

## Scope note — steps 7/8 deferred

`1_planning/design/MODEL_DEV_PLAN.md` steps 7 (OOD/anomaly gate) and 8 (quantization) are paused. This pipeline serves the **FP32 torch checkpoints directly** — no anomaly gate, no quantized weights. A genuinely novel foreign-matter type gets forced into whichever trained class the classifier finds closest (same caveat documented in `4_evaluation/classifier/2_calibrate_classifier.ipynb`).

## Models

| Stage | Checkpoint | Role |
|---|---|---|
| Detector | `artifacts/models/detector/one_class/yolov8n_optiong_coco_baseline_best.pt` | Class-agnostic bean localization (Option G, `1_planning/design/ADR-001-classification-method-comparison.md`). Test mAP50-95=0.6096. |
| Classifier | `artifacts/models/classifier/mobilenetv3_small_best.pt` | 17-class SCA category, collapsed to good/bad. `good` = `sca_category == "good"`; `bad` = everything else, including `foreign_matter_other`. Test binary accuracy=98.3% (`4_evaluation/classifier/1_test_classifier.ipynb`). |

Both load once at API startup (`src/backend/inference.py::BeanPipeline`), on GPU if available (falls back to CPU with a warning otherwise).

## Running locally

```bash
# 1. API (from project root)
uvicorn src.backend.main:app --host 127.0.0.1 --port 8000 --reload

# 2. Frontend (separate terminal)
cd src/frontend/static
python -m http.server 5500
```

Open `http://127.0.0.1:5500`. The frontend calls the API at `http://127.0.0.1:8000` (hardcoded in `src/frontend/static/index.html`'s `API_BASE` — change it there if you run the API on a different port).

You can also call the pipeline directly without the API, for a quick sanity check:

```bash
python src/backend/inference.py path/to/image.jpg
```

## Endpoints

### `GET /health`
```json
{"status": "ok"}
```

### `POST /predict` — single image
Multipart form, field name `file`.

```bash
curl -X POST http://127.0.0.1:8000/predict -F "file=@bean_tray.jpg"
```

Response:
```json
{
  "bean_count": 49,
  "good_count": 39,
  "bad_count": 10,
  "good_bad_ratio": 3.9,
  "good_percentage": 79.59,
  "detections": [
    {
      "bbox": [1866.06, 2219.54, 2021.93, 2382.64],
      "detector_confidence": 0.909,
      "sca_category": "good",
      "classifier_confidence": 0.984,
      "binary_label": "good"
    }
  ],
  "annotated_image_base64": "<base64 JPEG, boxes drawn per-class-color>",
  "filename": "bean_tray.jpg"
}
```

`good_bad_ratio` is `good_count / bad_count`, `null` if `bad_count == 0` (avoids divide-by-zero). `bean_count: 0` (no detections) is a **valid result**, not an error.

`annotated_image_base64` is the uploaded image with a colored box + `<class> <confidence>` label drawn per detection — one fixed color per SCA class (`src/backend/inference.py::CLASS_COLORS_BGR`, mirrored in `src/frontend/static/index.html`'s `CLASS_COLORS` for the legend). Decode and view directly: `data:image/jpeg;base64,<value>` as an `<img src>`, or `base64.b64decode(...)` to a file in Python.

### `POST /predict/batch` — multiple images, or one .zip
Multipart form, field name `files` (repeat for multiple images, or send exactly one `.zip`).

```bash
# multiple images
curl -X POST http://127.0.0.1:8000/predict/batch \
  -F "files=@tray1.jpg" -F "files=@tray2.jpg"

# zip of images
curl -X POST http://127.0.0.1:8000/predict/batch -F "files=@trays.zip"
```

Response:
```json
{
  "results": [
    {"filename": "tray1.jpg", "bean_count": 49, "good_count": 39, "bad_count": 10, "good_bad_ratio": 3.9, "good_percentage": 79.59, "detections": [ ... ], "annotated_image_base64": "..."},
    {"filename": "tray2.jpg", "bean_count": 50, "good_count": 28, "bad_count": 22, "good_bad_ratio": 1.27, "good_percentage": 56.0, "detections": [ ... ], "annotated_image_base64": "..."}
  ],
  "summary": {
    "total_images": 2,
    "images_ok": 2,
    "images_failed": 0,
    "total_beans": 99,
    "total_good": 67,
    "total_bad": 32,
    "overall_good_bad_ratio": 2.09,
    "overall_good_percentage": 67.68
  }
}
```

A per-image failure (bad file, corrupt image) shows up as an entry in `results` without `bean_count` (instead `error`/`message`/`filename`) — it does not abort the whole batch.

## Error responses

All errors return the shape `{"detail": {"error": "<code>", "message": "<human text>", "filename": "<name>"}}` with an appropriate HTTP status:

| Status | `error` code | When |
|---|---|---|
| 400 | `empty_file` | Uploaded file has 0 bytes |
| 400 | `corrupt_zip` | `.zip` upload isn't a valid zip |
| 400 | `empty_zip` | Zip has no supported image files inside |
| 400 | `batch_too_large` | More than 200 files/images in one request |
| 415 | `invalid_file_type` | Extension not in `.jpg .jpeg .png .bmp` |
| 400 | `corrupt_image` | File has a valid extension but isn't decodable as an image |
| 500 | `model_failure` | Detector or classifier raised during inference |

`no beans detected` is **not** an error — see `bean_count: 0` above.

## Open questions / decisions (resolved before build, for the record)

Per the original request, these were confirmed with the user before/during this build via `AskUserQuestion`:

1. **2-model architecture** — Option G detector (`yolov8n_optiong_coco_baseline_best.pt`) + MobileNetV3-Small classifier (`mobilenetv3_small_best.pt`), collapsed to binary via the classifier's own trained categories. Confirmed, not Option B.
2. **Compute** — GPU (RTX 4070), CPU fallback if CUDA unavailable. Caveat: don't run this API alongside another GPU-heavy job (training notebook, etc.) without checking VRAM headroom — see earlier CUDA OOM issue this session.
3. **Dependencies/ports** — `fastapi`, `uvicorn`, `python-multipart` added to `requirements.txt`. Single server on `:8000` — FastAPI now also serves the frontend (`StaticFiles` mount, same origin, no CORS needed), replacing the earlier two-server (`:8000` API + `:5500` static) setup. `uvicorn src.backend.main:app --host 0.0.0.0 --port 8000` so a tunnel can reach it; use `127.0.0.1` if you only ever want local access.
4. **good/bad mapping** — not actually ambiguous once classifier training landed: `good` = `sca_category == "good"`, `bad` = the other 16 trained classes (Category 1, Category 2, `foreign_matter_other`). No separate binary head — this is a post-hoc collapse of the 17-class softmax output, same logic already tested in `4_evaluation/classifier/1_test_classifier.ipynb`.

## Verified

- `src/backend/inference.py` tested standalone (`python src/backend/inference.py <image>`) before wiring the API.
- `/predict`, `/predict/batch` (multi-file and zip), and all listed error paths tested via `curl` against a live server.
- Frontend's single- and batch-result rendering verified in-browser against the exact response shapes above.

## Not built (explicitly out of scope per the request)

- Public deployment / hosting
- Auth, rate limiting, multi-user handling
- Steps 7 (OOD gate) / 8 (quantization) integration — the API serves FP32 checkpoints only
