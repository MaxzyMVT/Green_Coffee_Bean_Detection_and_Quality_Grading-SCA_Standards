# Phase 2: Data

Datasets live in `data/` (not in git). Run the folders in this order: `detector`, `classifier`, `real_factory`.

| Order | Notebook | What it does |
|---|---|---|
| detector 1 | `detector/1_build_detector_dataset.ipynb` | Real split, extra rock images, crop pools, single-bean holdout, synthetic scenes, `data.yaml` |
| detector 2 | `detector/2_validate_detector_dataset.ipynb` | Leakage, box and class-balance checks |
| classifier 1 | `classifier/1_build_classifier_dataset.ipynb` | One crop per bean, train / val / test CSVs |
| factory 1 | `real_factory/1_real_factory_detector_data.ipynb` | Detector boxes from factory trays (hand-drawn or automatic) |
| factory 2 | `real_factory/2_real_factory_classifier_data.ipynb` | Factory crops for the classifier, with a holdout |

Existing datasets are not rebuilt unless you set `REBUILD = True`.

The code these notebooks import is in [`lib/`](../lib/).
