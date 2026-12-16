# Phase 3: Training

| Order | Notebook | What it does |
|---|---|---|
| detector 1 | `detector/1_train_detector.ipynb` | `MODE`: class-agnostic baseline, or the multiclass trial |
| detector 2 | `detector/2_finetune_detector_real_factory.ipynb` | `LABELS`: `manual` (live model) or `pseudo` |
| classifier 1 | `classifier/1_train_classifier.ipynb` | `MODE`: `base` from ImageNet, or `finetune` on factory crops |

Edit the settings cell at the top, then Run All. A new run never overwrites existing
weights; it is saved as `<name>_run2`, `_run3`, and so on.
