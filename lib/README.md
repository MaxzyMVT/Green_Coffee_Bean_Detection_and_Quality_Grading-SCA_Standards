# lib

Code the notebooks import. Nothing here needs to be run by hand.

| File | What it does |
|---|---|
| `notebook_helpers.py` | Progress output, error diagnosis, overwrite protection |
| `common.py` | Class IDs and shared dataset helpers |
| `build_real_detector_split.py` | Real train / val / test split |
| `extract_crops.py`, `prep_plain_pool.py` | Cut bean crop pools |
| `compositor.py` | Synthetic tray scenes |
| `singlebean_eval.py` | Hold out single-bean photos for evaluation |
| `build_detector_yaml.py` | Writes detector `data.yaml` files |
| `validate_dataset.py` | Dataset checks |
| `diagnose_detection_vs_classification.py` | Separates missed beans from wrong labels |
| `generate_training_report.py` | HTML training report |
