# Running the models from weights only

This is for someone who has **just the checkpoint files** (no access to this
repo's dataset, training scripts, or the FastAPI server) and wants to run
detection + classification on their own machine -- any OS, with or without a
GPU.

## What you need

Three files, always together as a matched set:

| File | What it is |
|---|---|
| `yolov8n_optiong_realfactory_v4_best.pt` | detector (finds beans in a tray photo) |
| `mobilenetv3_small_realft_v4_best.pt` | classifier (grades each bean good/bad) |
| `mobilenetv3_small_classes.json` | the classifier's 17 class names, in the exact order its output layer uses |

These are the current best/recommended pair (see `1_planning/design/MODEL_DEV_PLAN.md` and
the session history for how they were picked). The `artifacts/` folder also has
many other `*_v1..v8*` files from tuning experiments -- ignore those unless
you specifically want to reproduce one; they are not drop-in interchangeable
(some have a different class count, see "Class count mismatches" below).

Plus one script: `5_deployment/tools/standalone_inference.py`. It has no dependency on
the rest of this repo -- copy it and the three files above anywhere.

## Install (per OS / GPU)

Python 3.10+ works; this was built and tested on 3.13. Steps:

```bash
pip install ultralytics opencv-python numpy pillow pillow-heif
```

Then install `torch` + `torchvision` matching your hardware -- this is the
only OS/GPU-specific step, since PyTorch ships different wheels per platform:

- **NVIDIA GPU (Windows/Linux)**: get the command for your CUDA version from
  https://pytorch.org/get-started/locally/ (pick your OS, pip, your CUDA
  version). Example for CUDA 12.6:
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
  ```
- **Apple Silicon (M1/M2/M3/M4 Mac)**: plain pip install gets GPU support for
  free via Metal (MPS backend), no separate index needed:
  ```bash
  pip install torch torchvision
  ```
- **CPU only (any OS, no GPU)**:
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  ```

Everything else (`ultralytics`, `opencv-python`, etc.) is the same package on
every OS -- no platform-specific installs needed beyond torch.

## Run it

```bash
python standalone_inference.py \
  --detector yolov8n_optiong_realfactory_v4_best.pt \
  --classifier mobilenetv3_small_realft_v4_best.pt \
  --classes mobilenetv3_small_classes.json \
  --image tray_photo.jpg \
  --out annotated.jpg
```

Prints `beans=N good=N bad=N good%=NN.N` and writes `annotated.jpg` (green
boxes = good, red = bad). Accepts `.jpg/.jpeg/.png/.bmp/.heic/.heif`.

The script auto-picks the best available device: CUDA GPU, then Apple
Silicon (MPS), then CPU. Force one explicitly with `--device cuda`,
`--device mps`, or `--device cpu` if auto-detection picks wrong or you want
to compare speeds.

CPU works everywhere but is meaningfully slower per image than GPU --
expect it to still be usable for one-off runs (a few seconds per tray photo),
just not real-time.

## What the output means

- `binary_label`: `good` or `bad`. This is decided by the classifier's
  probability for "good" against a **calibrated threshold of 0.60**, not a
  simple top-class vote -- see `GOOD_PROBABILITY_THRESHOLD` in the script.
  Don't change that constant without re-running
  `4_evaluation/classifier/2_calibrate_classifier.ipynb`'s sweep against your own use case;
  0.60 was picked to balance good/bad precision on this project's real
  factory holdout data specifically.
- `sca_category`: the specific one of 17 SCA defect categories the classifier
  picked (e.g. `full_black`, `broken_chipped`). `good`/`bad` above is derived
  from this plus the threshold, not just "is sca_category == good".
- `detector_confidence` / `confidence`: detector's box confidence and
  classifier's confidence in its own top pick, respectively -- both raw
  softmax/objectness numbers, not calibrated to "percent correct."

## Class count mismatches (read this before swapping checkpoints)

The classifier's output layer size is fixed at training time to however many
classes its training data covered. `mobilenetv3_small_classes.json` (17
classes) matches `mobilenetv3_small_best.pt` and every `*_realft_v*` variant.
But `mobilenetv3_small_c1c2_real_best.pt` was trained on a narrower data mix
and has only **16** classes (no `foreign_matter_other`) -- it needs
`mobilenetv3_small_c1c2_real_classes.json`, not the 17-class file. Loading a
checkpoint against the wrong classes.json will either crash (`size mismatch`
in `classifier[-1]`) or silently mislabel every prediction if the counts
happen to match by coincidence. Always use the classes.json saved alongside
the specific checkpoint you're loading, not "the" classes.json.

## Troubleshooting

- **`RuntimeError: Error(s) in loading state_dict... size mismatch`** -- your
  `--classes` file doesn't match your `--classifier` checkpoint's class
  count. See above.
- **HEIC file fails to load** -- `pillow-heif` isn't installed, or is an old
  version. `pip install -U pillow-heif`.
- **CUDA checkpoint loads on a CPU-only machine** -- this already works;
  `torch.load(..., map_location=device)` in the script handles it. If you
  hit a CUDA-related error anyway, force `--device cpu`.
- **Detector finds 0 beans on an otherwise normal photo** -- check the photo
  is a top-down, reasonably well-lit shot of beans on a plain background;
  the detector was trained on that framing, not close-ups or side angles.
- **Good/bad predictions look overconfident toward "bad"** -- this is a
  known, documented behavior on real-world (non-studio) photos; see this
  project's own real-factory evaluation notes (`4_evaluation/pipeline/1_evaluate_live_models.ipynb`,
  which writes `reports/real_factory_eval/`) for the measured accuracy on real photos
  versus the curated benchmark, before trusting outputs for anything
  consequential.
