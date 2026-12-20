# Phase 4: Evaluation

Start with `pipeline/1_evaluate_live_models.ipynb`: it scores what the app runs today.

| Notebook | What it does |
|---|---|
| `detector/1_test_detector.ipynb` | Scores every detector checkpoint (`MODE`: agnostic or multiclass) |
| `classifier/1_test_classifier.ipynb` | Per-class recall and good/bad accuracy for one checkpoint |
| `classifier/2_calibrate_classifier.ipynb` | Good/bad threshold and unknown-object distance |
| `pipeline/1_evaluate_live_models.ipynb` | Test sets, factory trays, visual spot check |
| `pipeline/2_benchmark_speed.ipynb` | Pipeline timing; optional INT8 export |
| `classifier/3_confusion_matrix.ipynb` | 17-class confusion matrix on the curated and factory test sets |
| `classifier/4_threshold_sweep.ipynb` | Good/bad results at different P(good) thresholds |
| `classifier/5_variants_and_errors.ipynb` | 16 vs 17 classes, and the factory crops judged wrong |
| `pipeline/3_timing_conditions.ipynb` | Time per image on GPU and CPU |
| `pipeline/4_factory_images_end_to_end.ipynb` | Whole pipeline on factory photos against hand-drawn boxes |
| `pipeline/5_lighting_touching_defects.ipynb` | Effect of lighting changes and touching beans; full-defect count |

The code these notebooks import is in [`lib/`](../lib/).
