"""Shared helpers for the project notebooks.

- live output: step banners, progress bars, inline images and plots
- errors: after any traceback, a "ROOT CAUSE" block says what broke and how to fix it
- safety: fresh_name() / fresh_path() so a re-run never overwrites a model weight
"""
from __future__ import annotations

import contextlib
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_BUILD_DET = "2_data/detector/1_build_detector_dataset.ipynb"
_BUILD_CLS = "2_data/classifier/1_build_classifier_dataset.ipynb"
_FACTORY_DET = "2_data/real_factory/1_real_factory_detector_data.ipynb"
_FACTORY_CLS = "2_data/real_factory/2_real_factory_classifier_data.ipynb"
_TRAIN_DET = "3_training/detector/1_train_detector.ipynb (or 2_finetune_detector_real_factory.ipynb)"
_TRAIN_CLS = "3_training/classifier/1_train_classifier.ipynb"

# path fragment -> notebook that creates it. First match wins, so most specific first.
PRODUCERS = [
    ("processed/classifier/real_factory_holdout", _FACTORY_CLS),
    ("processed/detector/real_factory", _FACTORY_DET),
    ("data_real_factory", _FACTORY_DET),
    ("processed/classifier", _BUILD_CLS),
    ("processed/detector", _BUILD_DET),
    ("data/synthetic", _BUILD_DET),
    ("artifacts/models/live", "nothing creates this: copy the weights you want the app to use into artifacts/models/live/"),
    ("artifacts/models/classifier", _TRAIN_CLS),
    ("artifacts/models/detector", _TRAIN_DET),
]

_PIP_NAMES = {"cv2": "opencv-python", "PIL": "pillow", "sklearn": "scikit-learn",
              "pillow_heif": "pillow-heif", "yaml": "pyyaml"}


def setup() -> None:
    """Call once, in the first cell of every notebook."""
    try:
        from IPython import get_ipython
        shell = get_ipython()
    except ImportError:
        shell = None
    if shell is not None:
        shell.set_custom_exc((Exception,), _on_error)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))  # for `from src.backend... import`
    print(f"project root: {ROOT}")
    try:
        import pandas  # noqa: F401  -- must load before torch, or the kernel can crash on Windows
    except ImportError:
        pass
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only)"
        print(f"torch {torch.__version__} | GPU: {gpu}")
    except ImportError:
        print("torch is not installed")


# ---------------------------------------------------------------- live output
def _took(start: float) -> str:
    s = time.time() - start
    return f"{s:.1f}s" if s < 90 else f"{s / 60:.1f} min"


@contextlib.contextmanager
def step(title: str):
    print(f"\n▶ {title}", flush=True)
    start = time.time()
    try:
        yield
    except BaseException:
        print(f"✘ {title} -- failed after {_took(start)}", flush=True)
        raise
    print(f"✔ {title} ({_took(start)})", flush=True)


def skip(title: str, why: str) -> None:
    print(f"⏭ {title} -- skipped: {why}", flush=True)


def progress(items, desc: str = "", total: int | None = None, leave: bool = True):
    from tqdm import tqdm
    return tqdm(items, desc=desc, total=total, leave=leave, file=sys.stdout, ncols=90)


def show_images(images, titles=None, cols: int = 3, size: float = 4.0) -> None:
    """images: file paths or BGR arrays. Missing files are reported, not fatal."""
    import cv2
    import matplotlib.pyplot as plt

    loaded = []
    for i, item in enumerate(images):
        img = cv2.imread(str(item)) if isinstance(item, (str, Path)) else item
        if img is None:
            print(f"(cannot show, file missing or unreadable: {item})")
            continue
        title = titles[i] if titles else (Path(item).name if isinstance(item, (str, Path)) else "")
        loaded.append((img, title))
    if not loaded:
        return
    cols = min(cols, len(loaded))
    rows = (len(loaded) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (img, title) in zip(axes.flat, loaded):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9)
    plt.tight_layout()
    plt.show()


class LivePlot:
    """A chart that redraws in place after every epoch."""

    def __init__(self, panels: dict[str, list[str]]):
        self.panels, self.handle = panels, None

    def update(self, history: list[dict]) -> None:
        import matplotlib.pyplot as plt
        from IPython.display import display

        fig, axes = plt.subplots(1, len(self.panels), figsize=(5 * len(self.panels), 3), squeeze=False)
        for ax, (title, keys) in zip(axes[0], self.panels.items()):
            for k in keys:
                ax.plot([h["epoch"] for h in history], [h[k] for h in history], marker="o", ms=3, label=k)
            ax.set_title(title)
            ax.set_xlabel("epoch")
            ax.legend()
        fig.tight_layout()
        if self.handle is None:
            self.handle = display(fig, display_id=True)
        else:
            self.handle.update(fig)
        plt.close(fig)


# ---------------------------------------------------------------- safety
@contextlib.contextmanager
def argv(args: list):
    """Run a library's command-line main() with these arguments."""
    old = sys.argv
    sys.argv = ["notebook", *map(str, args)]
    try:
        yield
    finally:
        sys.argv = old


def fresh_name(name: str, outputs: list[str]) -> str:
    """outputs: path templates containing {name}. Returns name, or name_run2, _run3 ...
    so that none of the outputs exists yet."""
    candidate, n = name, 1
    while any(Path(t.format(name=candidate)).exists() for t in outputs):
        n += 1
        candidate = f"{name}_run{n}"
    if candidate != name:
        print(f"'{name}' already has results, saving as '{candidate}' so nothing is overwritten")
    return candidate


def fresh_path(path: Path) -> Path:
    path = Path(path)
    name = fresh_name(path.stem, [str(path.with_name("{name}" + path.suffix))])
    return path.with_name(name + path.suffix)


# ---------------------------------------------------------------- root cause
def _deepest(exc: BaseException) -> BaseException:
    seen = set()
    while id(exc) not in seen:
        seen.add(id(exc))
        nxt = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
        if nxt is None:
            break
        exc = nxt
    return exc


def _where(tb) -> str:
    """The last line of *project* code (a notebook cell or a repo file) before the failure."""
    frames = traceback.extract_tb(tb)
    mine = [f for f in frames
            if "ipykernel_" in f.filename or f.filename.startswith("<")
            or (f.filename.startswith(str(ROOT)) and Path(f.filename).name != "notebook_helpers.py")]
    if not mine:
        return ""
    f = mine[-1]
    place = "notebook cell" if ("ipykernel_" in f.filename or f.filename.startswith("<")) \
        else Path(f.filename).relative_to(ROOT).as_posix()
    return f"{place}, line {f.lineno}:  {(f.line or '').strip()}"


def _producer(text: str) -> str | None:
    norm = text.replace("\\\\", "/").replace("\\", "/")
    for fragment, notebook in PRODUCERS:
        if fragment in norm:
            return notebook
    return None


def _stale_path(text: str) -> str | None:
    """An absolute path in the message that points outside this project folder."""
    norm = text.replace("\\\\", "/").replace("\\", "/")
    for m in re.finditer(r"[A-Za-z]:/[^'\"\n,\]]+?/(?:data|artifacts)/", norm):
        if not m.group(0).lower().startswith(ROOT.as_posix().lower() + "/"):
            return m.group(0)
    return None


def diagnose(exc: BaseException) -> tuple[str, str]:
    """(what went wrong, what to do)"""
    kind, text = type(exc).__name__, str(exc)
    low = text.lower()

    if isinstance(exc, ModuleNotFoundError):
        name = (exc.name or "").split(".")[0]
        if (ROOT / name).is_dir() or (ROOT / "lib" / f"{name}.py").exists():
            return (f"'{name}' is code from this project, but Python cannot find it.",
                    "Run the notebook's first cell (it sets the import path), then run this cell again.")
        return (f"Python package '{name}' is not installed in this kernel.",
                f"Run in a cell:  %pip install {_PIP_NAMES.get(name, name)}   then restart the kernel.")
    if "out of memory" in low:
        return ("The GPU ran out of memory.",
                "Lower BATCH in the settings cell, stop other GPU programs (the web server too), "
                "then restart the kernel.")
    if "no cuda gpu" in low or "not compiled with cuda" in low or "no cuda-capable" in low:
        return ("PyTorch cannot see an NVIDIA GPU.",
                "Install the CUDA build:  pip install torch torchvision --force-reinstall "
                "--index-url https://download.pytorch.org/whl/cu126")
    stale = _stale_path(text)
    if stale and ("not found" in low or "exist" in low or "missing" in low or "no such" in low):
        return (f"A dataset list or config still points to another folder: {stale}",
                "The project was moved or copied. In data/processed/**/*.txt and *.yaml, replace that "
                f"prefix with {ROOT.as_posix()}/")
    if isinstance(exc, FileNotFoundError) or any(
            k in low for k in ("missing", "does not exist", "not found", "no checkpoints", "no images found")):
        maker = _producer(text)
        if "data/external" in text.replace("\\", "/"):
            return ("A source dataset is missing from data/external (it is not stored in git).",
                    "Copy data/external from a machine that has it.")
        if maker:
            return ("A file this step needs has not been created yet.", f"Run first:  {maker}")
        return ("A file or folder this step needs is missing.", "Check the path in the message above.")
    if "!_src.empty()" in text or "!ssize.empty()" in text or "'nonetype' object has no attribute 'shape'" in low:
        return ("An image could not be read, so OpenCV got an empty picture.",
                "The file named just above is missing, damaged, or its path has non-English characters.")
    if "size mismatch" in low and "state_dict" in low:
        return ("The checkpoint was trained with a different number of classes than the class list used here.",
                "Use the *_classes.json saved with that checkpoint, or pick a matching checkpoint.")
    if "num_samples=0" in low or isinstance(exc, ZeroDivisionError):
        return ("The dataset ended up empty, usually because a filter removed every row.",
                "Check SOURCES / MODE in the settings cell and the row counts printed above.")
    if isinstance(exc, PermissionError):
        return ("Windows refused access to a file, usually because another program has it open.",
                "Close Excel, image viewers or another kernel using the file, then run again.")
    if isinstance(exc, KeyError):
        return (f"Expected column or key {text} is not in the data.",
                "The CSV or JSON is from an older version. Rebuild it (REBUILD = True).")
    if isinstance(exc, NameError):
        return (f"{text}. A cell that defines it has not run.", "Use Run All, or run the cells above first.")
    return (f"{kind}: {text}", "Start from the project line shown above and check the values it uses.")


def report(exc: BaseException, tb=None) -> None:
    cause = _deepest(exc)
    what, fix = diagnose(cause)
    print("\n" + "=" * 72)
    print("ROOT CAUSE")
    print("=" * 72)
    print(f"  What : {what}")
    where = _where(cause.__traceback__ or tb)
    if where:
        print(f"  Where: {where}")
    print(f"  Fix  : {fix}")
    print(f"  Error: {type(cause).__name__}: {str(cause)[:400]}")
    print("=" * 72, flush=True)


def _on_error(shell, etype, value, tb, tb_offset=None):
    shell.showtraceback((etype, value, tb), tb_offset=tb_offset)
    try:
        report(value, tb)
    except Exception as helper_error:  # never hide the real error behind a helper bug
        print(f"(could not diagnose: {helper_error})")
    return []
