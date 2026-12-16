# Phase 4: Evaluation

Start with `pipeline/1_evaluate_live_models.ipynb`: it scores what the app runs today.

| Notebook | What it does |
|---|---|
| `detector/1_test_detector.ipynb` | Scores every detector checkpoint (`MODE`: agnostic or multiclass) |
| `classifier/1_test_classifier.ipynb` | Per-class recall and good/bad accuracy for one checkpoint |
| `classifier/2_calibrate_classifier.ipynb` | Good/bad threshold and unknown-object distance |
| `pipeline/1_evaluate_live_models.ipynb` | Test sets, factory trays, visual spot check |
| `pipeline/2_benchmark_speed.ipynb` | Pipeline timing; optional INT8 export |

The code these notebooks import is in [`lib/`](../lib/).
