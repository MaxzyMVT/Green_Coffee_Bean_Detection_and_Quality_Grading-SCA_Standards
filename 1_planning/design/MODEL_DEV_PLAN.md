# Model Development Plan — Dataset Format → Training → Testing

Scope: the model-development track only — dataset format, detector training, classifier training, and testing/validation. Hardware rig (Phase 2), operator UI/integration (Phase 5), and factory deployment (Phase 7) live in the project plan and aren't covered here. Architecture and taxonomy decisions referenced below are already made — see [ADR-001](ADR-001-classification-method-comparison.html) (why two models, Option G) and [defect_standard.html](../standard/defect_standard.html) (SCA taxonomy, Specialty grading logic).

**Revision note:** this version trains the classifier directly on the full SCA taxonomy — no binary good/bad collapse, no deferred "v2" step. Every place below that used to say "collapsed to binary" or "v1 trains binary" now reads as the classifier's actual multi-class output.

**Execution order (RESOLVED — Option B trial concluded, Option G selected):** ADR-001 adopted Option G (YOLO detector + CNN classifier) as the committed architecture. Before sinking build time into Stage B, we empirically tested whether a single **multi-class** YOLOv8n (Option B — one model detects *and* classifies) could get close enough on its own. It didn't clear the gate:

- **Option B outcome**: `lib/diagnose_detection_vs_classification.py` found all 5 Category 1 classes (`full_black`, `full_sour`, `dried_cherry_pod`, `fungus_damaged`, `severe_insect_damage`) at **0% correct recall** on the real test set — localization was fine (87.8% localization-only recall) but classification wasn't, and low per-class test N (see `2_data/detector/2_validate_detector_dataset.ipynb`) meant the aggregate mAP never told the real story. Per the trial's own decision rule, this misses the gate — Option B is not adopted.
- **Decision**: proceed with Option G, Stage B (classifier) is now the active plan, not conditional.
- **Frozen Stage-A detector**: `artifacts/models/detector/one_class/yolov8n_optiong_coco_baseline_best.pt` — trained on the agnostic (`--class-mode agnostic`) real+synthetic data, test mAP50-95=0.6096, mAP50=0.8655. This edged out a second Option-G candidate that fine-tuned from Option B's checkpoint instead of COCO (0.6076 mAP50-95, near tie) — see `3_training/detector/1_train_detector.ipynb`. This is the checkpoint Stage B below produces its classifier crops from — don't retrain/swap it mid-Stage-B, that would silently invalidate classifier eval numbers.
- Option B's data/scripts stay in the repo (`data/processed/detector_multiclass/`, `--class-mode multiclass`) as a documented, concluded experiment — not deleted, not the active path.

Steps 5–10 below (classifier training onward) are Option G's Stage B — **now the near-term work**, not started yet.

## 0. Inputs this plan depends on

- **Phase 1 confirmed SCA class list** — which Category 1/Category 2 defect types and Foreign Matter sub-types actually occur on this factory's floor. Blocks finalizing the dataset schema's category enum (step 1.4). If not yet confirmed, start with the full reference list in `defect_standard.md` and narrow later — don't block dataset scaffolding on it.
- **Captured plate images + QC labels** from Phase 2/3. This plan assumes that pipeline feeds it; it doesn't cover capture or labeling-tool setup (see `1_planning/labeling/README.md`).

## 1. Dataset format

Two datasets come out of the same labeling pass, because the pipeline is two models (YOLOv8n detector, class-agnostic; MobileNetV3-Small classifier, full SCA multi-class). Don't build one and bolt on the other later — the manifest below produces both from a single label export.

### 1.1 Directory layout

```
data/
  raw/                          # untouched captured plate photos (factory captures, not yet started)
    <sample_id>/
      tile_00.jpg ... tile_08.jpg   # 9 tiles per sample (3x3), per PROJECT_PLAN.md
      meta.json                     # sample_id, capture timestamp, batch/origin info

  labeled/
    manifest.csv                  # single source of truth, see 1.4
    crops/
      <crop_id>.jpg                # one file per labeled instance, classifier input

  external/                     # raw, untouched third-party datasets (source of truth downloads)
    Classification_1/                                    # single-bean defect crops, no bbox
    Classification_2(have rosated use green only)/        # roast-stage crops, only Green used
    coffee-bean-defect.v3i.yolov8/                        # real bbox photos — the only real detector-eval source
    Synthetic_Green Coffee Beans R3.v1i.yolov8/           # pre-made synthetic composites, paste-source only

  synthetic/                    # everything WE generate — always source=synthetic, split=train, never eval
    pools/                       # extracted/cached alpha-masked paste-crops, merged by SCA class ONLY —
      good/  broken_chipped/  full_black/  ...  unresolved_black/   # no per-dataset subfolder; origin lives in the manifest, not the path
      pool_manifest.csv          # every pool's crops merged here — pool_crop_id, source_dataset, sca_category, ...
    detector_scenes/             # composited tray scenes, --class-mode agnostic (Option G) — every box class 0
      images/train/  labels/train/  synthetic_manifest.csv
    detector_scenes_multiclass/  # same pool, --class-mode multiclass (Option B trial) — real CLASS_ID per box,
      images/train/  labels/train/  synthetic_manifest.csv   # unresolved-class buckets never sampled at all (see execution-order note above)

  processed/
    detector/                     # Option G (class-agnostic) YOLO export
      real/                        # real detector split from external/coffee-bean-defect.v3i.yolov8, --class-mode agnostic
      data_real_only.yaml  data_real_synthetic.yaml   # Stage A ablation configs, see step 3
      train_real_only.txt  train_real_synthetic.txt
    detector_multiclass/          # Option B trial — identical shape, --class-mode multiclass
      real/                        # same source images, labels carry real CLASS_ID; boxes with no resolvable class dropped
      data_real_only.yaml  data_real_synthetic.yaml  train_real_only.txt  train_real_synthetic.txt
    classifier/                   # generated from manifest.csv — only needed if Option B's trial underperforms
      train.csv  val.csv  test.csv   # filtered/derived views of manifest.csv
```

`processed/` is generated, not hand-maintained — regenerate from `manifest.csv` whenever labels change, don't edit split files by hand.

### 1.2 Detector label format (YOLO)

Standard YOLO txt format, one file per tile image, one line per instance, normalized 0–1:

```
<class_id> <x_center> <y_center> <width> <height>
```

Two variants exist now (see the execution-order note above) — same box math, different `class_id` and `names:`:

**Option G, `--class-mode agnostic` (default):** `class_id` is always `0` — there is only one class, `object` (bean or foreign matter, undifferentiated; see ADR-001 for why the detector stays class-agnostic).

```yaml
path: processed/detector
train: images/train
val: images/val
test: images/test
names:
  0: object
```

**Option B, `--class-mode multiclass`:** `class_id` is the real `CLASS_ID` (1.4) for that instance's `sca_category`. Any box whose category is unresolved (`black`/`infested`/`sour` severity) or reserved (`anomaly_unclassified`) is dropped from the label file, not written as some placeholder id — an image can legitimately end up with zero boxes.

```yaml
path: processed/detector_multiclass
train: images/train
val: images/val
test: images/test
names:
  0: good
  1: full_black
  # ... through 16: foreign_matter_other — full table in 1.4, generated by
  # lib/build_real_detector_split.py / build_detector_yaml.py --class-mode multiclass
```

### 1.3 Classifier manifest schema (`manifest.csv`)

This is the master file. One row per labeled instance (crop). Columns:

| Column | Type | Notes |
|---|---|---|
| `crop_id` | string | Unique ID, matches `crops/<crop_id>.jpg` |
| `sample_id` | string | Which plate/sample this instance came from — **the split grouping key** |
| `tile_id` | string | Which of the 9 tiles |
| `bbox_x, bbox_y, bbox_w, bbox_h` | float (normalized) | Same box as the detector label, for traceability |
| `sca_category` | enum | Full granularity: `good`, or a specific Category 1/2/Foreign Matter type (e.g. `full_black`, `partial_sour`, `foreign_matter_stone`) — see `defect_standard.md` for the reference list, narrowed to Phase 1's confirmed subset. **This is the classifier's training target — the model predicts this directly, not a collapsed label.** |
| `sca_class_group` | enum | `good` / `category_1` / `category_2` / `foreign_matter` — derived from `sca_category`, used for full-defect-equivalent weighting at aggregation time and for grouped reporting in evaluation (step 6) |
| `binary_label` | enum | `good` / `bad` — derived (`bad` = anything not `good`). Not a training target anymore; kept only as a convenience column for the factory-floor %good/bad rollup and for quick sanity checks, computed from `sca_category` at read time. |
| `labeler_id` | string | Who labeled it — needed for the Category 1/Foreign Matter spot-check review called out in `1_planning/labeling/README.md` |
| `split` | enum | `train` / `val` / `test` — assigned at the `sample_id` level, never per-crop (see 1.5) |
| `source` | enum | `real` / `synthetic` — hard split, never inferred. Gates step 1.5/1.6's train-only rule: any row with `source=synthetic` must have `split=train`; a synthetic row in val/test is a pipeline bug, not a labeling choice. |
| `source_dataset` | string | Which actual dataset/directory this crop's pixels originated from — see the origin table below. Distinct from `source`: two rows can both be `source=synthetic` but come from different `source_dataset` paste-pools, and provenance still needs to trace back to the original download for licensing/audit purposes even after compositing. |

**Origin table — `source_dataset` values, their directory, and `source`:**

| `source_dataset` value | Directory | `source` | Notes |
|---|---|---|---|
| `factory_capture` | `data/raw/<sample_id>/` → `data/labeled/` | real | Not started — the actual factory rig output, once Phase 2/3 land. This is the only origin that will carry real `sample_id`/plate grouping; everything below is single-bean-per-image, so `sample_id` for those effectively equals the crop itself (see 1.5's leakage note — doesn't apply the same way to bootstrap data). |
| `coffee-bean-defect.v3i.yolov8` | `data/external/coffee-bean-defect.v3i.yolov8/` | real | Only real-bbox dataset today. `train` split feeds paste-crop pools; `val`/`test` are the project's real-only detector eval set — never touched by extraction (see step 4). |
| `Classification_1` | `data/external/Classification_1/` | real | Feeds both the classifier pool and the paste-crop pool directly (single bean, plain bg, no bbox needed). |
| `Classification_2(have rosated use green only)` | `data/external/Classification_2(have rosated use green only)/{train,test}/Green/` | real | Only the `Green` subfolder is used; `Dark`/`Light`/`Medium` (roasted) are out of scope and never enter any manifest. `train` and `test` crops are pooled together — no eval-leakage concern here, since neither is *our* held-out eval set. |
| `Synthetic_Green Coffee Beans R3.v1i.yolov8` | `data/external/Synthetic_Green Coffee Beans R3.v1i.yolov8/` | **real crops, synthetic composition** | The downloaded dataset is itself pre-made synthetic composites — treated as a paste-crop *source* (`extract_crops.py` pulls individual beans back out), never used as finished training scenes. |

Composited-scene rows (`source=synthetic`, from `lib/compositor.py`) reuse these exact same `source_dataset` values — each pasted instance's origin is looked up directly from `data/synthetic/pools/pool_manifest.csv` (`compositor.load_provenance()`, keyed by crop filename) at paste time, not inferred from a directory. Pools are merged by SCA class only (`data/synthetic/pools/<class>/`, no per-dataset subfolder — see 1.1), so this manifest lookup is the *only* place origin survives once crops are merged; that's why `pool_manifest.csv`'s `source_dataset` column has to be correct at merge time (a source folder such as `Green` must be recorded under its real dataset name). One `source_dataset` value per row is enough for dataset-composition audits (e.g. "how much of this training run's `full_black` came from Classification_1 vs coffee-bean-defect") — which is the actual use case this column exists for.

### 1.4 Category enum (starting point — replace with Phase 1's confirmed list)

`good`, `full_black`, `full_sour`, `dried_cherry_pod`, `fungus_damaged`, `severe_insect_damage`, `partial_black`, `partial_sour`, `parchment`, `floater`, `immature_quaker`, `withered`, `shell`, `broken_chipped`, `hull_husk_fragment`, `slight_insect_damage`, `foreign_matter_stone`, `foreign_matter_stick`, `foreign_matter_other`, `anomaly_unclassified` (reserved — for OOD-gate-flagged instances a human later reviews and assigns a real category to; never a training label on its own).

**Classifier label encoding (`sca_category` → int, `lib/common.py`'s `CLASS_ID`):**

| ID | Class | ID | Class | ID | Class |
|---|---|---|---|---|---|
| 0 | good | 6 | partial_black | 12 | shell |
| 1 | full_black | 7 | partial_sour | 13 | broken_chipped |
| 2 | full_sour | 8 | parchment | 14 | hull_husk_fragment |
| 3 | dried_cherry_pod | 9 | floater | 15 | slight_insect_damage |
| 4 | fungus_damaged | 10 | immature_quaker | 16 | foreign_matter_other *(reserved)* |
| 5 | severe_insect_damage | 11 | withered | 17 | anomaly_unclassified *(reserved)* |

Order is `good` → Category 1 (0-tolerance) → Category 2 (ratio-weighted) → two reserved slots that are never assigned as a training label today: `foreign_matter_other` (excluded — see 1.3's `sca_category` note on unresolved classes) and `anomaly_unclassified` (OOD-gate output only). `foreign_matter_stone`/`foreign_matter_stick` above have **no ID yet** — nothing in any current dataset resolves to them (real gap, unchanged from earlier). **Rule: append-only.** Once training starts against this encoding, an already-trained checkpoint's output layer means IDs 0-17 specifically — never renumber an existing entry, only add new ones after 17.

### 1.5 Split strategy

**Split by `sample_id`, never by individual crop.** A plate photo contributes ~300 crops (3,000 instances / 9 tiles); if crops from the same plate land in both train and val, the split leaks (lighting/batch-specific cues let the model "cheat"). Assign each `sample_id` to train/val/test wholesale, propagate to every crop and tile from that sample.

Target ratios: 70/15/15. Stratify by `sca_class_group` at the sample level as best-effort (make sure val/test each contain some Category 1 and Foreign Matter examples, not just an unlucky all-good split) — with Category 1 defects expected to be rare, this may mean manually curating which samples land in val/test rather than a pure random split. Explicitly reserve **at least one Foreign Matter sub-type for test-only** (withheld from train entirely) to test the OOD/anomaly gate per ADR-001's action items.

### 1.6 Synthetic data (detector training only, never eval)

Cut-paste synthetic scenes exist to give the detector more training density than real captures alone provide yet — not to pad evaluation numbers.

- **Source crops**: alpha-masked bean/foreign-matter crops extracted from existing labeled images (both the YOLO-labeled set and the single-bean classification-only set — the latter has no boxes but works fine as a paste source since the synthetic generator assigns its own box).
- **Rescale** each paste crop so its px/bean matches the target real capture's px/bean (measured from real tiles) — mismatched scale is the easiest way to make synthetic data teach the wrong thing.
- **Compose** onto synthetic tray backgrounds (plain/matte, matching the real rig's backdrop) with known boxes inherited from the paste operation — some overlap/touching pairs deliberately, since that's the case real data underrepresents early and the case step 4's gate metric cares about most.
- **Tag provenance**: every synthetic image/label gets `source=synthetic` in its manifest row (or a parallel synthetic manifest) — never merge silently with real rows. This tag is what step 1.5's split logic and step 4's eval-set filter key off.
- **Train-only, hard rule**: synthetic `sample_id`s are never assigned to `val` or `test`. A model can look great against paste-generator artifacts (edge blending, lighting mismatch, shadow absence) it learned to exploit and still fail on real trays — real-only eval is the only way to catch that.

### 1.7 Naming conventions

- `sample_id`: `YYYYMMDD-<batch>-<sequence>`, e.g. `20260301-batchA-004`.
- `crop_id`: `<sample_id>_<tile_id>_<instance_index>`, e.g. `20260301-batchA-004_tile03_0142`.
- Keep IDs stable once assigned — downstream splits, manifests, and eval reports all key off them.

## 2. Data validation (run before every training job, not just once)

1. **Leakage check**: assert no `sample_id` appears in more than one split.
2. **Schema check**: every `manifest.csv` row has a valid `sca_category` (in the confirmed enum), a `binary_label` correctly derived from it, and a `crops/<crop_id>.jpg` that exists and opens.
3. **Class balance report**: count per `sca_category` and `sca_class_group`, per split. Flag any confirmed category with zero examples in val or test — that category can't be evaluated and shouldn't be silently ignored.
4. **Box sanity**: detector labels have `0 < width,height <= 1`, boxes don't degenerate to zero area.

Script this once (`lib/validate_dataset.py`), run it as a gate before every training run — cheap, catches the leakage/imbalance mistakes that are expensive to discover after training.

## 3. Detector training — YOLOv8n, class-agnostic (Stage A, current focus)

- Input: 640×640 tiles (per ADR-001's compute assumptions).
- Single class (`object`), transfer-learned from a COCO-pretrained YOLOv8n checkpoint.
- **Train set is real + synthetic combined** (synthetic per step 1.6). Start with a mix ratio around 1:1–1:2 real:synthetic (exact ratio is an ablation, not a fixed number — see below), and lean more real as real capture volume grows.
- Augmentation: standard YOLO augmentations (mosaic, flip, scale) are fine here — class-agnostic detection doesn't care about color/texture fidelity the way the classifier does. Keep mosaic on; it helps with the dense small-object case this project has.
- Train from `processed/detector/` per `data.yaml`, filtered to `split=train` (real + synthetic both present here).
- Log: box loss, objectness loss, mAP@0.5 — but see step 4, mAP alone isn't the gating metric here.
- **Ablation, not optional**: also train a real-only run (same config, synthetic excluded from train) and compare both against the same real-only test set in step 4. This is the only way to know synthetic data is actually helping rather than just adding noise or paste-artifact overfitting — don't skip it because the combined run "looks fine" on its own.

## 4. Detector evaluation — real data only

- **Val and test sets are real-only, no exceptions.** Filter `processed/detector/{images,labels}/{val,test}` to `source=real` before running any eval — a synthetic image in val/test invalidates the number regardless of how the model was trained.
- Standard mAP@0.5 / mAP@0.5:0.95 as a general health check.
- **Primary gate metric: recall on touching/overlapping-bean cases specifically** (tag these in `manifest.csv` or a side annotation during labeling — a boolean `is_touching` flag per instance is enough). This is the number ADR-001's action items call out as the one that justifies Option G's added complexity over classical segmentation — measure it explicitly, don't infer it from overall mAP.
- Compare against classical segmentation's failure rate on the same cases (Phase 3 bootstrap tool) as the baseline to beat.
- **Real+synthetic vs real-only comparison**: report both training runs' metrics side by side on the same real test set. Ship the real+synthetic checkpoint only if it beats real-only on the touching-bean recall gate — if synthetic data doesn't measurably help on real eval, don't carry it forward into Stage B just because more train data feels safer.

## 3a/4a. Option B trial — multi-class YOLOv8n (decides whether Stage B happens at all)

Run before committing to Stage B, per the execution-order note. Same procedure as steps 3-4, `data/processed/detector_multiclass/` instead of `data/processed/detector/`, `--class-mode multiclass` on every build script:

- Train + real-only-vs-real+synthetic ablation, identical structure to step 3.
- Eval on the same real val/test images as Option G (same underlying photos — only the label files differ between the two trees), but now the gate is **per-class recall**, not one touching-bean number:
  - Category 1 classes (`full_black`, `full_sour`, `dried_cherry_pod`, `fungus_damaged`, `severe_insect_damage`) and `foreign_matter_other` — near-zero false-negative target, same standard step 6 sets for the classifier, because Specialty's zero-tolerance framing doesn't care which architecture produced the miss.
  - Category 2 classes — recall target per Phase 1 (placeholder: reasonably permissive, these carry ratio-weight not zero-tolerance).
  - `good` — still worth checking; a model overcalling `good` on marginal beans is a certification risk in the other direction.
- **Decision rule — RESOLVED**: Option B did not clear the Category 1/Foreign Matter recall gate (0% correct recall on all 5 Category 1 classes, see execution-order note above). Falling back to Option G: the agnostic Stage-A detector is trained and frozen (`artifacts/models/detector/one_class/yolov8n_optiong_coco_baseline_best.pt`), Stage B proceeds below.

---
**Stage boundary — steps 5–10 are Stage B, now the active work, not started yet.** Frozen Stage-A checkpoint: `artifacts/models/detector/one_class/yolov8n_optiong_coco_baseline_best.pt` (test mAP50-95=0.6096) — use this exact checkpoint to produce classifier crops for every step below; don't retrain/swap it mid-Stage-B, that would silently invalidate classifier eval numbers.

---

## 5. Classifier training — MobileNetV3-Small, full SCA multi-class

- Input: crops resized to 96×96 (per ADR-001's compute assumptions — not the 224×224 ImageNet default).
- Transfer-learned from ImageNet, **softmax head over N classes** (`good` + every confirmed Category 1 type + every confirmed Category 2 type + every confirmed Foreign Matter sub-type), trained directly on `sca_category` — no binary collapse at any point in the pipeline.
- **Augmentation caution**: color and subtle discoloration are real defect signals here (Full Sour, Partial Black, Foreign Matter staining), and now they're what *distinguishes classes from each other*, not just good from bad. Standard aggressive color-jitter augmentation can teach the model to blur exactly the cues that separate, say, Partial Black from Full Black. Prefer geometric augmentation (rotation, flip, small crop jitter) over strong color/brightness augmentation; if color augmentation is used, keep it mild and validate it doesn't tank per-class recall in step 6.
- **Class weighting is more load-bearing than it was for binary.** `good` will dominate the dataset by a wide margin, and within the `bad` classes, Category 1/Foreign Matter types will themselves be rare relative to Category 2. Use class-weighted loss (inverse frequency or similar) or oversampling — a naive unweighted softmax over 15-20 classes will let the model collapse rare classes into whichever common class they resemble most, which is precisely the failure mode Specialty's zero-tolerance rule can't absorb.
- **Data volume per class matters more now.** Binary only needed "enough bad examples to learn a boundary"; a stable per-class head needs real support in each class (see `1_planning/labeling/README.md`'s revised ~30-50/class floor). If a confirmed class has too few examples to train reliably, flag it back to Phase 3 rather than training on it anyway and trusting the number.
- Batch training on `train` split; early stopping on `val` macro-F1 (averaged evenly across classes, not accuracy — accuracy on an imbalanced multi-class problem rewards ignoring rare classes, macro-F1 doesn't).

## 6. Classifier evaluation — this is the step that actually matters most

- Overall accuracy/macro-F1 on `test` split — necessary but not sufficient, report it, don't stop there.
- **Per-class recall**: for every confirmed `sca_category`, compute recall (did the model correctly identify instances of this specific class, not just call them "not good"). This is where a model that looks great in aggregate can quietly fail on a rare Category 1 type — check every confirmed category individually, especially:
  - Each Category 1 type at 1:1 (Full Black, Full Sour, Dried Cherry/Pod, Fungus Damaged) — near-zero false-negative target, no slack (see `defect_standard.html`).
  - Severe Insect Damage — 5:1 ratio, slightly more slack, still treated seriously.
  - Foreign Matter sub-types — same near-zero tolerance as Category 1.
- **Category-1-vs-anything-bad matters, but isn't the whole story anymore.** A prediction of Partial Black when the true label is Full Black is a wrong *category* even though both are "bad" — and it changes the full-defect-equivalent score computed in aggregation (1:1 weight vs a ratio weight). Report the full per-class confusion matrix, not just a collapsed good/bad one — confusions *within* the bad classes affect the certification-relevant score, not just the factory-floor %good/bad.
- **Go/no-go gate**: set the Category 1/Foreign Matter recall threshold in Phase 1's target-setting (see `defect_standard.html` checklist), and treat it as a hard release gate for the classifier — a model that clears overall accuracy but misses this gate isn't shippable, full stop, regardless of how good the blended number looks.
- Confusion analysis: for false negatives on Category 1/Foreign Matter specifically, inspect the actual crops — this is usually where you discover a lighting/pixel-budget problem rather than a model problem (worth checking before assuming more training data fixes it).
- **Full-defect-equivalent score check**: since aggregation now computes this directly from per-class predictions, validate it end-to-end on a handful of `test` samples — recompute the score by hand from ground-truth labels, compare to what the trained model's predictions produce on the same samples. This catches aggregation-logic bugs (wrong ratio applied, reference-weight normalization missing) that per-class recall alone won't surface.

## 7. OOD / anomaly gate calibration

- Extract embeddings (penultimate-layer features) from the trained classifier for the `good` and known-`bad` training distributions.
- Fit a distance-to-nearest-class-centroid (or simple shape/size/color outlier heuristic) threshold on `val`.
- **Test against the withheld Foreign Matter sub-type from step 1.5** — confirm it gets flagged as anomaly (and therefore counted bad) rather than silently classified as good. This is the specific test ADR-001's action items call for; don't skip it because the classifier's own metrics already look fine — this tests a failure mode the classifier's metrics can't see by construction (it never saw this type in training).

## 8. Quantization & edge benchmarking

- Export both models to INT8 (TFLite or ONNX + TensorRT) per the plan's Jetson Orin Nano target.
- **Re-run step 4 and step 6's gate metrics on the quantized models** — quantization can shift recall on rare classes disproportionately; don't assume the FP32 numbers still hold post-quantization.
- Benchmark real per-sample latency on actual Jetson hardware, classifier **batched** (32–64 crops/batch, per ADR-001) — replace the ADR's ≈3.5–5.5s/sample estimate with a measured number, check it against Phase 1's throughput requirement.

## 9. End-to-end integration test

- Run a handful of full samples through capture → segment → classify → aggregate → report.
- Confirm reported %good/bad **and** the SCA full-defect-equivalent score/Specialty pass-fail match a manual recount/manual SCA tally on those samples.
- Confirm a sample deliberately spiked with a known Foreign Matter item reports it as bad, with the correct sub-type, a traceable crop + confidence in the archived output.

## 10. Certification-adjacent validation (handoff to Phase 6)

- Live comparison against a manual SCA-protocol grading session (ideally a certified Q-grader or the factory's most SCA-literate QC staff).
- Report: overall agreement rate, plus the Category 1/Foreign Matter recall slice as its own explicit pass/fail line — this is what actually determines whether the model is fit to ship, per `defect_standard.html`'s zero-tolerance framing.
- Package model version, dataset version (manifest hash/date), and these results together — certification evidence needs to trace a specific report back to a specific trained model and dataset snapshot, not just "the model" in the abstract.

## Deliverables checklist

**Stage A — DONE, Option G selected:**
- [x] Manifest schema implemented, `source`/`source_dataset` tagged (step 1–2)
- [x] `lib/validate_dataset.py` — leakage/schema/balance/provenance checks, gates every training run
- [x] Synthetic cut-paste generator producing tagged, train-only scenes (step 1.6) — `lib/{extract_crops,prep_plain_pool,compositor}.py`, deliberate touching-bean fraction, verified visually
- [x] Trained YOLOv8n detector (agnostic, real+synthetic on the rebalanced/stratified split + `coffee bean.v6i.yolov8`) — `artifacts/models/detector/one_class/yolov8n_optiong_coco_baseline_best.pt`, test mAP50-95=0.6096, mAP50=0.8655 (`3_training/detector/1_train_detector.ipynb`)
- [x] Ablation reported: COCO-init vs Option-B-checkpoint-init, near tie (0.6096 vs 0.6076) — COCO baseline selected as frozen Stage-A checkpoint
- [ ] Real-only vs real+synthetic ablation on the agnostic real+synthetic split specifically — not yet rerun since the stratified re-split (only the Option B multiclass version of this ablation ran pre-rebalance)
- [ ] Touching-bean-specific recall (the actual ADR-001 justification metric, distinct from aggregate mAP) — still needs an `is_touching` flag not yet in the manifest

**Option B trial — CONCLUDED, not adopted:**
- [x] Multi-class detector data built (`data/processed/detector_multiclass/`, `--class-mode multiclass`) — kept in repo as a documented experiment, not the active path
- [x] Fixed classifier label encoding (`CLASS_ID`, `lib/common.py`) — 17 trainable classes (0-16) + 1 reserved (17, `anomaly_unclassified`, never a training label)
- [x] Trained multi-class YOLOv8n, per-class recall measured — all 5 Category 1 classes at 0% correct recall (`lib/diagnose_detection_vs_classification.py`)
- [x] Decision made: Option B missed the gate — fall back to Option G, Stage B is the active plan

**Stage B — now active, not started:**
- [ ] Trained MobileNetV3-Small classifier (full SCA multi-class head), fed by the frozen Stage-A detector checkpoint, meeting the Category 1/Foreign Matter recall gate (step 6)
- [ ] Full-defect-equivalent score computation validated against hand-computed ground truth on held-out samples (step 6)
- [ ] Calibrated OOD/anomaly gate, tested against a withheld Foreign Matter type (step 7)
- [ ] Quantized (INT8) versions of both models, re-validated post-quantization (step 8)
- [ ] Measured Jetson Orin Nano per-sample latency vs. throughput requirement (step 8)
- [ ] End-to-end integration test passed on real samples (step 9)
- [ ] Validation report vs. manual SCA-protocol grading, Category 1 recall gate documented (step 10)

## Open dependencies / blockers

- Phase 1's confirmed SCA category list (blocks finalizing step 1.4's enum — start with the full reference list and narrow, don't block on this).
- Phase 1's exact recall/false-negative targets for Category 1/Foreign Matter (blocks the hard gate numbers in steps 4, 6, 10 — proceed with "near-zero" as a placeholder target until Phase 1 sets the number).
- Real captured images from Phase 2's rig (early training can bootstrap on phone/rough-rig captures per PROJECT_PLAN.md Phase 3, but final validation needs the real rig's output).
- Reference sample size resolution (300g/350g vs 500g, sub-sample vs scale-and-normalize — see `defect_standard.html`) — now blocks the full-defect-equivalent score being certification-grade, not deferrable to a later phase.
