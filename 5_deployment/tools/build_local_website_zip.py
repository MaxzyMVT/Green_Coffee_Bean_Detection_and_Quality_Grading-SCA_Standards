"""Package the local web app (FastAPI backend + static frontend + the 2 live
model checkpoints) into one self-contained zip, so it can be handed to a
non-dev teammate as a single file -- unzip, run the install script once, run
the start script, open a browser. No git clone, no repo access needed.

Always reads the *live* checkpoints from src/backend/inference.py (DETECTOR_CKPT /
CLASSIFIER_CKPT) rather than a hardcoded filename, so re-running this after a
checkpoint swap packages whatever is actually deployed today.

Usage: python 5_deployment/tools/build_local_website_zip.py
Output: dist/coffee-bean-grading-local.zip
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.backend.inference import CLASSIFIER_CKPT, CLASSIFIER_CLASSES_PATH, DETECTOR_CKPT  # noqa: E402

DIST_DIR = PROJECT_ROOT / "dist"
STAGE_DIR = DIST_DIR / "_stage"
ZIP_PATH = DIST_DIR / "coffee-bean-grading-local.zip"

# Only what the running app needs -- no dataset,
# no training scripts, no notebooks.
LOCAL_REQUIREMENTS = """\
opencv-python-headless
numpy
pillow
pillow-heif
ultralytics
fastapi
uvicorn
python-multipart
"""

START_BAT = r"""@echo off
cd /d "%~dp0"
echo Starting Coffee Bean Grading server...
echo Once you see "Application startup complete", open http://127.0.0.1:8000 in your browser.
echo Press CTRL+C in this window to stop the server.
python -m uvicorn src.backend.main:app --host 127.0.0.1 --port 8000
pause
"""

START_SH = r"""#!/bin/bash
cd "$(dirname "$0")"
echo "Starting Coffee Bean Grading server..."
echo 'Once you see "Application startup complete", open http://127.0.0.1:8000 in your browser.'
echo "Press CTRL+C in this window to stop the server."
python3 -m uvicorn src.backend.main:app --host 127.0.0.1 --port 8000
"""

INSTALL_BAT = r"""@echo off
cd /d "%~dp0"
echo Installing required packages (one-time setup, needs internet)...
echo.
echo Step 1/2: base packages
pip install -r requirements-local.txt
echo.
echo Step 2/2: torch (pick based on your laptop -- see the guide PDF/Word doc for which one)
echo If you're not sure, just press Enter to use the safe default (works on every laptop).
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
echo.
echo Done. Now run 2_start.bat
pause
"""

INSTALL_SH = r"""#!/bin/bash
cd "$(dirname "$0")"
echo "Installing required packages (one-time setup, needs internet)..."
echo
echo "Step 1/2: base packages"
pip3 install -r requirements-local.txt
echo
echo "Step 2/2: torch"
pip3 install torch torchvision
echo
echo "Done. Now run ./2_start.sh"
"""


def copy_tree(src: Path, dst: Path, ignore_names: set[str] = frozenset()) -> None:
    def ignore(_dir, names):
        return {n for n in names if n in ignore_names or n == "__pycache__"}
    shutil.copytree(src, dst, ignore=ignore)


def main() -> None:
    for p in (DETECTOR_CKPT, CLASSIFIER_CKPT, CLASSIFIER_CLASSES_PATH):
        assert p.exists(), f"missing live checkpoint: {p} -- fix src/backend/inference.py or re-download it first"

    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True)

    # --- code -------------------------------------------------------------
    copy_tree(PROJECT_ROOT / "src" / "backend", STAGE_DIR / "src" / "backend")
    shutil.copy2(PROJECT_ROOT / "src" / "__init__.py", STAGE_DIR / "src" / "__init__.py")
    copy_tree(PROJECT_ROOT / "src" / "frontend" / "static", STAGE_DIR / "src" / "frontend" / "static")

    # --- models (only the 2 live checkpoints, not the whole artifacts/ dir) --
    (STAGE_DIR / "artifacts" / "models" / "live").mkdir(parents=True)
    shutil.copy2(DETECTOR_CKPT, STAGE_DIR / "artifacts" / "models" / "live" / DETECTOR_CKPT.name)
    shutil.copy2(CLASSIFIER_CKPT, STAGE_DIR / "artifacts" / "models" / "live" / CLASSIFIER_CKPT.name)
    shutil.copy2(CLASSIFIER_CLASSES_PATH, STAGE_DIR / "artifacts" / "models" / "live" / CLASSIFIER_CLASSES_PATH.name)

    # --- install / start helpers ------------------------------------------
    (STAGE_DIR / "requirements-local.txt").write_text(LOCAL_REQUIREMENTS, encoding="utf-8")
    (STAGE_DIR / "1_install.bat").write_text(INSTALL_BAT, encoding="utf-8")
    (STAGE_DIR / "1_install.sh").write_text(INSTALL_SH, encoding="utf-8")
    (STAGE_DIR / "2_start.bat").write_text(START_BAT, encoding="utf-8")
    (STAGE_DIR / "2_start.sh").write_text(START_SH, encoding="utf-8")
    for sh in ("1_install.sh", "2_start.sh"):
        (STAGE_DIR / sh).chmod(0o755)

    # --- zip it up ----------------------------------------------------------
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(STAGE_DIR.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(STAGE_DIR))

    shutil.rmtree(STAGE_DIR)

    size_mb = ZIP_PATH.stat().st_size / 1e6
    print(f"detector:   {DETECTOR_CKPT.name}")
    print(f"classifier: {CLASSIFIER_CKPT.name}")
    print(f"wrote {ZIP_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
