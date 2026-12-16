# artifacts

Model weights, training records and logs. Not in git, except `models/live/` and two starting files.

| Folder | Contents |
|---|---|
| `models/live/` | **What the app loads.** Two weights and the class list |
| `models/detector/one_class/` | Detectors that only find beans (was `option_g`) |
| `models/detector/multiclass/` | Multiclass detector trial (was `option_b`) |
| `models/classifier/` | Bean classifiers and their class lists |
| `models/pretrained/` | Downloaded starting weights |
| `models/exports/` | ONNX / INT8 experiments, created by the benchmark notebook |
| `runs/` | Training records: scores, plots, settings (weight copies removed) |
| `logs/` | Old training logs |

## Putting a new model live

Training never writes into `models/live/`. To switch models, copy the new weight file into
`models/live/`, then update the file name in `src/backend/inference.py`.

Never delete weights.
