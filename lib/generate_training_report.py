"""Self-contained HTML comparison report for the Option B training trial
(YOLOv8n / YOLOv9t / YOLO11n). Reads whatever is on disk right now — safe to
call mid-training (partial results.csv, no best.pt yet) or after completion.
No plotting library dependency: training curves are inline SVG polylines.

Importable (3_training/detector/1_train_detector.ipynb calls write_report directly) or
runnable standalone for a periodic status update:

    python generate_training_report.py --project-root . --models yolov8n yolov9t yolo11n
"""
from __future__ import annotations

import argparse
import csv
import html
from datetime import datetime, timezone
from pathlib import Path

METRIC_COL = "metrics/mAP50-95(B)"
MAP50_COL = "metrics/mAP50(B)"
PRECISION_COL = "metrics/precision(B)"
RECALL_COL = "metrics/recall(B)"


def read_results_csv(run_dir: Path) -> list[dict]:
    path = run_dir / "results.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [{k.strip(): v.strip() for k, v in row.items()} for row in reader]


def sparkline_svg(values: list[float], width: int = 240, height: int = 48, color: str = "#4f6b4a") -> str:
    if not values:
        return '<span style="color:#999">no data yet</span>'
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    n = len(values)
    pts = []
    for i, v in enumerate(values):
        x = (i / max(n - 1, 1)) * (width - 4) + 2
        y = height - 4 - ((v - lo) / span) * (height - 8)
        pts.append(f"{x:.1f},{y:.1f}")
    polyline = " ".join(pts)
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'xmlns="http://www.w3.org/2000/svg" style="display:block">'
        f'<polyline points="{polyline}" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linejoin="round" stroke-linecap="round"/></svg>'
    )


def model_status(run_dir: Path, run_summaries: dict, name: str) -> dict:
    rows = read_results_csv(run_dir)
    best_ckpt = run_dir / "weights" / "best.pt"
    epochs_run = len(rows)
    val_map_series = [float(r[METRIC_COL]) for r in rows if r.get(METRIC_COL)]
    best_val_map = max(val_map_series) if val_map_series else None

    if name in run_summaries:
        status = "complete"
    elif epochs_run > 0:
        status = "in progress"
    else:
        status = "not started"

    return {
        "status": status,
        "epochs_run": epochs_run,
        "best_val_map50_95": best_val_map,
        "val_map_series": val_map_series,
        "best_ckpt_exists": best_ckpt.exists(),
        "rows": rows,
    }


def render_row(name: str, st: dict, run_summaries: dict, weights_out: Path) -> str:
    badge_color = {"complete": "#4f6b4a", "in progress": "#93691f", "not started": "#999"}[st["status"]]
    test = run_summaries.get(name)
    if test is not None and not test.get("transfer_learned", True):
        weight_note = '<br><span class="badge" style="background:#93691f" title="No verified pretrained source available — see notebook config cell">from-scratch</span>'
    else:
        weight_note = ""
    test_map = f"{test['test_map50_95']:.4f}" if test else "—"
    test_map50 = f"{test['test_map50']:.4f}" if test else "—"
    test_p = f"{test['test_precision']:.4f}" if test else "—"
    test_r = f"{test['test_recall']:.4f}" if test else "—"
    train_min = f"{test['train_minutes']:.1f} min" if test else "—"
    best_val = f"{st['best_val_map50_95']:.4f}" if st["best_val_map50_95"] is not None else "—"
    weights_path = weights_out / f"{name}_best.pt"
    weights_cell = html.escape(str(weights_path)) if weights_path.exists() else "not saved yet"

    return f"""
    <tr>
      <td><strong>{html.escape(name)}</strong><br><span class="badge" style="background:{badge_color}">{st['status']}</span>{weight_note}</td>
      <td>{st['epochs_run']}</td>
      <td>{sparkline_svg(st['val_map_series'])}</td>
      <td>{best_val}</td>
      <td>{test_map}</td>
      <td>{test_map50}</td>
      <td>{test_p}</td>
      <td>{test_r}</td>
      <td>{train_min}</td>
      <td style="font-family:monospace; font-size:0.8em">{weights_cell}</td>
    </tr>"""


CATEGORY_1 = {"full_black", "full_sour", "dried_cherry_pod", "fungus_damaged", "severe_insect_damage"}


def stacked_bar_svg(pure_miss_pct: float, wrong_class_pct: float, correct_pct: float, width: int = 280, height: int = 22) -> str:
    x = 0
    segs = []
    for pct, color in ((pure_miss_pct, "#8c3b2e"), (wrong_class_pct, "#93691f"), (correct_pct, "#4f6b4a")):
        w = width * pct / 100
        if w > 0:
            segs.append(f'<rect x="{x:.1f}" y="0" width="{w:.1f}" height="{height}" fill="{color}"/>')
        x += w
    return (
        f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block; border-radius:3px; overflow:hidden">{"".join(segs)}</svg>'
    )


def render_diagnostics_section(name: str, d: dict) -> str:
    bar = stacked_bar_svg(d["pure_miss_pct"], d["wrong_class_pct"], d["correct_pct"])
    per_class_rows = []
    for cls, s in sorted(d["per_class"].items(), key=lambda kv: kv[1]["correct_pct"]):
        is_cat1 = cls in CATEGORY_1
        row_style = ' style="background:rgba(140,59,46,0.12)"' if is_cat1 and s["correct"] == 0 else ""
        cat1_tag = ' <span class="badge" style="background:#8c3b2e">Cat 1</span>' if is_cat1 else ""
        confused = f"confused with <strong>{html.escape(s['top_confused_with'])}</strong> x{s['top_confused_count']}" if s["top_confused_with"] else "—"
        per_class_rows.append(
            f"""<tr{row_style}>
              <td>{html.escape(cls)}{cat1_tag}</td>
              <td>{s['n_gt']}</td>
              <td>{s['pure_miss_pct']:.0f}%</td>
              <td>{s['wrong_class_pct']:.0f}%</td>
              <td><strong>{s['correct_pct']:.0f}%</strong></td>
              <td style="font-size:0.85em">{confused}</td>
            </tr>"""
        )

    gap = d["localization_recall_pct"] - d["correct_pct"]
    return f"""
    <div style="margin:20px 0;">
      <h3 style="margin-bottom:6px;">{html.escape(name)} — detection vs classification breakdown</h3>
      <p style="font-size:0.9em; margin:4px 0 8px;">
        {bar}
        <span style="color:#8c3b2e">■ never localized ({d['pure_miss_pct']:.1f}%)</span> &nbsp;
        <span style="color:#93691f">■ found, wrong class ({d['wrong_class_pct']:.1f}%)</span> &nbsp;
        <span style="color:#4f6b4a">■ found, correct class ({d['correct_pct']:.1f}%)</span>
      </p>
      <p style="font-size:0.9em;">Localization-only recall <strong>{d['localization_recall_pct']:.1f}%</strong> vs full recall <strong>{d['correct_pct']:.1f}%</strong>
      — a {gap:.1f}-point gap is pure classification failure (object found, wrong label), not a detection problem.</p>
      <table>
        <thead><tr><th>Class</th><th>N</th><th>Miss</th><th>Wrong class</th><th>Correct</th><th>Top confusion</th></tr></thead>
        <tbody>{''.join(per_class_rows)}</tbody>
      </table>
    </div>"""


def recommendation_html(models: list[str], run_summaries: dict) -> str:
    if len(run_summaries) < len(models):
        pending = [m for m in models if m not in run_summaries]
        return (
            f'<div class="callout warn"><strong>Not final yet</strong> — still waiting on: '
            f'{", ".join(html.escape(p) for p in pending)}. Recommendation below reflects completed runs only.</div>'
        )
    best_name = max(run_summaries, key=lambda n: run_summaries[n]["test_map50_95"])
    best = run_summaries[best_name]
    scratch_models = [n for n, s in run_summaries.items() if not s.get("transfer_learned", True)]
    scratch_note = (
        f'<br><span style="font-size:0.9em">Note: {", ".join(html.escape(n) for n in scratch_models)} trained from random '
        f"initialization (no verified pretrained weights available), the others were transfer-learned — this comparison "
        f"isn't apples-to-apples on convergence speed/final accuracy, it's disclosed, not hidden.</span>"
        if scratch_models
        else ""
    )
    return f"""
    <div class="callout decision">
      <strong>Best by test mAP50-95: {html.escape(best_name)}</strong> ({best['test_map50_95']:.4f})<br>
      <span style="font-size:0.9em">This ranks models on aggregate test mAP — it does NOT confirm the Category 1/Foreign Matter
      per-class recall gate the Option B decision rule actually needs (MODEL_DEV_PLAN.md 3a/4a). Several classes still have
      no real eval coverage (see 2_data/detector/2_validate_detector_dataset.ipynb) — their recall is untested regardless of which
      model wins here.</span>{scratch_note}
    </div>"""


def write_report(
    project_root: Path,
    runs_dir: Path,
    models: list[str],
    run_summaries: dict,
    weights_out: Path,
    diagnostics: dict | None = None,
) -> Path:
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "option_b_training_report.html"

    statuses = {name: model_status(runs_dir / name, run_summaries, name) for name in models}
    rows_html = "\n".join(render_row(name, statuses[name], run_summaries, weights_out) for name in models)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    diagnostics = diagnostics or {}
    diagnostics_html = (
        "".join(render_diagnostics_section(name, diagnostics[name]) for name in models if name in diagnostics)
        if diagnostics
        else '<p class="meta">Detection-vs-classification diagnostic not run yet for any model.</p>'
    )

    html_doc = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Option B training report</title>
<style>
  :root {{ --paper:#f1efe5; --ink:#202821; --moss:#4f6b4a; --moss-deep:#33452f; --warn:#93691f; --line:#d8d3c2; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --paper:#1b1f1a; --ink:#e8e6da; --moss:#7fa876; --moss-deep:#9cc492; --warn:#d9ac52; --line:#3a4038; }}
  }}
  body {{ background:var(--paper); color:var(--ink); font-family:-apple-system,Segoe UI,sans-serif; max-width:1100px; margin:32px auto; padding:0 20px; }}
  h1 {{ font-size:1.5em; }}
  table {{ border-collapse:collapse; width:100%; margin:16px 0; font-size:0.92em; }}
  th, td {{ border-bottom:1px solid var(--line); padding:8px 10px; text-align:left; vertical-align:middle; }}
  th {{ color:var(--moss-deep); font-weight:600; }}
  .badge {{ display:inline-block; color:#fff; border-radius:3px; padding:1px 6px; font-size:0.75em; margin-top:4px; }}
  .callout {{ border-left:3px solid var(--moss); padding:10px 16px; margin:16px 0; background:rgba(127,168,118,0.08); border-radius:0 4px 4px 0; }}
  .callout.warn {{ border-color:var(--warn); }}
  .callout.decision {{ border-color:var(--moss); }}
  .meta {{ color:#888; font-size:0.85em; }}
</style>
</head>
<body>
  <h1>Option B training report — YOLOv8n / YOLOv9t / YOLO11n</h1>
  <p class="meta">Last updated: {now}</p>
  <p>Multi-class detector trial per <a href="../1_planning/design/MODEL_DEV_PLAN.md">MODEL_DEV_PLAN.md</a> 3a/4a and
  <a href="../1_planning/design/ADR-001-classification-method-comparison.html">ADR-001</a> Addendum 2. Trained on
  <code>data/processed/detector_multiclass/data_real_synthetic.yaml</code>.</p>

  <table>
    <thead><tr>
      <th>Model</th><th>Epochs</th><th>Val mAP50-95 curve</th><th>Best val mAP50-95</th>
      <th>Test mAP50-95</th><th>Test mAP50</th><th>Test P</th><th>Test R</th><th>Train time</th><th>Weights</th>
    </tr></thead>
    <tbody>{rows_html}</tbody>
  </table>

  {recommendation_html(models, run_summaries)}

  <h2 style="margin-top:28px;">Detection vs classification diagnosis</h2>
  <p class="meta" style="margin-bottom:4px;">Recall alone conflates "never found the object" with "found it, wrong label" — this splits the two apart per class, via <code>lib/diagnose_detection_vs_classification.py</code>. Category 1 classes (zero-tolerance, MODEL_DEV_PLAN.md 3a/4a) flagged and highlighted when correct recall is 0%.</p>
  {diagnostics_html}

  <p class="meta">Regenerate: <code>python lib/generate_training_report.py --project-root . --models {' '.join(models)}</code></p>
</body>
</html>
"""
    report_path.write_text(html_doc, encoding="utf-8")
    return report_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", required=True, type=Path)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument(
        "--diagnose",
        action="store_true",
        help="Also run the detection-vs-classification diagnostic for any model with a saved best.pt. "
        "Off by default for standalone/periodic calls — it runs inference over the whole test set on the "
        "GPU, which competes with a still-training model for VRAM if one is active.",
    )
    args = ap.parse_args()

    runs_dir = args.project_root / "artifacts" / "runs" / "detect"
    weights_out = args.project_root / "artifacts" / "models" / "detector" / "multiclass"

    diagnostics = {}
    if args.diagnose:
        import sys

        sys.path.insert(0, str(Path(__file__).parent))
        import diagnose_detection_vs_classification as diag

        real_dir = args.project_root / "data" / "processed" / "detector_multiclass" / "real"
        for name in args.models:
            ckpt = weights_out / f"{name}_best.pt"
            if ckpt.exists():
                print(f"Diagnosing {name}...")
                diagnostics[name] = diag.diagnose(str(ckpt), real_dir)

    # Standalone runs don't have in-memory run_summaries (test-split metrics) —
    # only what's already reflected in each model's results.csv / weights dir.
    path = write_report(args.project_root, runs_dir, args.models, run_summaries={}, weights_out=weights_out, diagnostics=diagnostics)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
