# ADR-001: Classification Model & Method Comparison

> Formatted, easier-to-read version: [ADR-001-classification-method-comparison.html](ADR-001-classification-method-comparison.html). This `.md` file is the diff-friendly source — keep both in sync when editing.

**Status:** Accepted — Option G adopted as v1 (2026-08-11)
**Date:** 2026-08-11
**Deciders:** Project lead, factory QC lead (once assigned per Phase 1)

## Context

The project plan commits to a classical-segmentation + small-CNN-classifier pipeline (with an OOD/anomaly gate for foreign matter) as the v1 approach, targeting **SCA Green Coffee Classification, Specialty grade**, on a 3-month timeline. Worth explicitly comparing that choice against the field before locking further engineering effort into it — especially against YOLO-family end-to-end detectors, since that's the obvious "why not just use YOLO" question.

Specialty allows **zero** Category 1 (Primary) defects — no tolerance band, unlike Category 2 or a generic accuracy target. That's a standing evaluation criterion for every option below: it's not enough for an option to have good *average* accuracy, it has to have near-perfect Category 1/Foreign Matter recall specifically, since a single false negative there can wrongly certify an ineligible lot as Specialty. This sharpens the "certification audit trail" and "Foreign Matter / novel-anomaly detection" dimensions in particular — they're not nice-to-haves, they're what Specialty's zero-tolerance threshold actually demands.

Constraints that shape every option below (from the plan, unchanged):
- ~2,700–3,000 bean instances per sample, each only ~6–10px across in a single untiled shot — the binding constraint on every method, not just the current one.
- Edge inference on Jetson Orin Nano, no cloud.
- Output needed: **full SCA multi-class prediction, shipped now** — good, or a specific Category 1/Category 2 type, or a specific Foreign Matter sub-type, per instance, plus photo evidence for audit trail. (Earlier drafts of this ADR scoped v1 as binary with multi-class deferred to a "v2 enhancement" — that split is gone; the plan now ships full SCA-category classification directly.) See [defect_standard.html](../standard/defect_standard.html) for the full taxonomy. This changes the labeling-cost comparison across options below: every option now needs to actually support full-category output, not just tolerate full-category *labels* while predicting binary.
- No labeled data exists yet — labeling throughput is the #1 schedule risk already flagged in the plan.

## Options Considered

### Option A (current): Classical segmentation + CNN classifier + OOD anomaly gate
Background subtraction/watershed finds every blob; MobileNetV3-Small/EfficientNet-Lite0 classifies each crop against the **full SCA taxonomy** (good / Category 1 type / Category 2 type / Foreign Matter sub-type) directly — no binary collapse; embedding-distance or heuristic outlier check flags unrecognized blobs as anomaly.

| Dimension | Assessment |
|---|---|
| Complexity | Medium — 3 loosely-coupled stages, each independently debuggable |
| Labeling burden | Crop-level labels only (cheapest label type: one class per crop) |
| Edge throughput @ ~3,000 instances | Segmentation is near-free (classical CV); classifier runs 3,000 small forward passes per sample — batchable, fits Jetson Orin Nano budget |
| Handles touching/overlapping beans | Weak — classical segmentation struggles once beans touch; plan already flags YOLOv8n-seg as a fallback here |
| Foreign Matter / novel-anomaly detection | Good — purpose-built OOD gate, open-set by design |
| Certification audit trail | Strong — every instance has its own crop + class + confidence |
| Maturity / tooling | High — every piece (OpenCV, small CNNs, TFLite/ONNX) is well-trodden |

**Pros:** Cheapest labels, most mature tooling, easiest to debug stage-by-stage, already reinforced for FO/anomaly handling.
**Cons:** Segmentation quality is a hard dependency and its failure mode (touching beans) isn't solved, just deferred to a fallback.

### Option B: YOLOv8/YOLO11 object detection (end-to-end boxes + class)
Single-stage detector trained directly on tile images, outputs bounding box + class per bean in one forward pass per tile — no separate segmentation stage. Since the plan now requires full SCA multi-class output, this option's box class head would have to carry **every confirmed Category 1/Category 2/Foreign Matter type**, not a binary label — box annotators would need to assign the full category at draw/correct time, not just accept/reject a box.

| Dimension | Assessment |
|---|---|
| Complexity | Medium — one model, but training/tuning an anchor-free detector on thousands of tiny objects per image is a different skill set than the current stack's |
| Labeling burden | **Highest cost driver in this comparison now that binary parity no longer applies.** Needs per-instance bounding boxes labeled with the full SCA category (10-20+ classes depending on Phase 1's confirmed list), not just objectness. Box annotation on ~3,000 tiny, touching objects per image, each requiring a specific category judgment while drawing/correcting the box, is materially slower than G's split of (cheap class-agnostic box correction) + (separate crop classification) — G avoids this cost entirely by keeping the detector class-agnostic regardless of classifier taxonomy. |
| Edge throughput | Good — nano variants (YOLOv8n) are built for edge, single pass per tile beats crop-and-classify loop |
| Handles touching/overlapping beans | Better than classical segmentation — detector learns to separate touching instances directly, this is YOLO's actual strength here |
| Foreign Matter / novel-anomaly detection | Weak by default — closed-set classifier head, unseen defect/Foreign Matter types get forced into the nearest trained SCA class unless a rejection/OOD mechanism is bolted on separately (defeats "end-to-end" simplicity) |
| Certification audit trail | Good — box + class + confidence per instance |
| Maturity / tooling | High — YOLO is the most battle-tested option in this whole list |

**Pros:** Best raw detection performance on crowded/touching small objects; mature, fast, well-documented on Jetson.
**Cons:** Bounding-box labeling cost is the real cost driver, and it lands on the schedule's already-tightest resource (QC staff time); open-set anomaly handling isn't free.

### Option C: YOLOv8/YOLO11-seg (instance segmentation variant)
Same as B but outputs a pixel mask per bean instead of a box.

| Dimension | Assessment |
|---|---|
| Complexity | Medium-high — heavier model, mask post-processing |
| Labeling burden | Highest of all options — polygon/mask annotation per instance, on ~3,000 instances/image, is the most expensive label type here by a wide margin |
| Edge throughput | Noticeably slower than box-only YOLO at this instance density; may not clear the phase-1 throughput target on Jetson Orin Nano without careful tuning |
| Handles touching/overlapping beans | Best of all options — exact boundaries even when beans touch |
| Foreign Matter / novel-anomaly detection | Same weakness as Option B |
| Certification audit trail | Best — precise mask area could even support downstream weight/volume estimates later |
| Maturity / tooling | High, but heavier to deploy quantized on edge than box-only YOLO |

**Pros:** Most precise instance separation and per-bean area data.
**Cons:** Label cost and inference cost both spike — hard to justify within a 3-month schedule given the pixel-budget problem is the real bottleneck, not instance-boundary precision.

### Option D: Semantic segmentation (U-Net/DeepLabV3) + connected-components counting
Pixel-level classifier labels every pixel {background, good-bean, SCA defect-category, Foreign Matter}; connected-component labeling on each class mask yields counts.

| Dimension | Assessment |
|---|---|
| Complexity | Medium — one segmentation model, simpler post-processing than instance methods |
| Labeling burden | High — full pixel-mask annotation, though slightly cheaper than instance polygons since adjacent same-class beans don't need separated boundaries |
| Edge throughput | Reasonable — one dense pass per tile, no per-instance loop |
| Handles touching/overlapping beans | Poor for **counting** — touching same-class beans merge into one connected component, undercounting is a real risk exactly where it matters (dense plate) |
| Foreign Matter / novel-anomaly detection | Medium — a 4th "unknown" class can be trained but is still closed-set at the pixel level |
| Certification audit trail | Weaker — evidence is a mask overlay, not a clean per-instance crop, less intuitive for a human auditor |
| Maturity / tooling | High (U-Net is standard), but a poor structural fit for a **counting** task specifically |

**Pros:** Avoids instance-detection complexity entirely.
**Cons:** Undercounting touching beans is disqualifying for a system whose whole output is a count/percentage — not recommended.

### Option E: One-class anomaly detection (autoencoder / PatchCore-style) trained only on good beans, + lightweight classifier for known defect types
Train a model only on "good bean" patches; anything reconstructing/scoring poorly is flagged bad/foreign without ever being shown a labeled bad example. Pair with a small supervised classifier for defect *types* once flagged.

| Dimension | Assessment |
|---|---|
| Complexity | Medium — standard approach in industrial visual inspection (MVTec-style problems), but less familiar territory for this team than plain CNN classification |
| Labeling burden | Lowest of any option needing accuracy — only "good" examples need to be collected in volume; Category 1/Category 2/Foreign Matter examples needed only in small numbers for the secondary type-classifier that assigns the SCA category once something is flagged |
| Edge throughput | Good — lightweight autoencoder or feature-distance model, cheap per-instance |
| Handles touching/overlapping beans | Doesn't address segmentation at all — still needs Option A's or B's instance-finding step upstream |
| Foreign Matter / novel-anomaly detection | Best of all options — this *is* open-set detection by construction, not a bolted-on gate |
| Certification audit trail | Good, same as Option A once paired with a segmentation front-end |
| Maturity / tooling | Medium — less plug-and-play than YOLO or a standard CNN classifier, more hyperparameter/threshold tuning to get right |

**Pros:** Directly solves the "catch anomalies we never labeled" requirement better than any bolt-on gate; cuts labeling burden for the hardest class (bad/FO, which is naturally rarer and more varied than good beans).
**Cons:** Needs its own segmentation/detection front-end (not standalone), threshold calibration is finicky, less mature tooling than YOLO.

### Option F: Density/count regression (crowd-counting style, e.g. CSRNet/P2PNet), no per-instance output
A CNN trained to directly regress a good-count / bad-count (or density map) from the whole tile image — skips detection and segmentation entirely.

| Dimension | Assessment |
|---|---|
| Complexity | Low model complexity, but unusual/less-supported architecture for this team |
| Labeling burden | Point/dot annotations (click each bean's center + full SCA category, since that's the required output now) rather than boxes/masks. A per-class density map — one per SCA category — is needed to recover per-category counts at all, multiplying this cost close to B's full-category box labels. Moot given the audit-trail disqualifier below, but worth noting the "cheap" pitch this option originally had assumed binary output. |
| Edge throughput | Very good — single dense forward pass, no per-instance loop at all |
| Handles touching/overlapping beans | Its whole design point — built for exactly this kind of dense, overlapping small-object counting |
| Foreign Matter / novel-anomaly detection | Poor — density regression has no natural mechanism to flag "this is a different kind of object," it just counts |
| Certification audit trail | **Weakest of all options, and structurally disqualifying given SCA's own scoring method** — SCA's full-defect-equivalent score requires knowing *which category* each defect fell into to apply the right weight (1:1 for Category 1, ratio-weighted for Category 2); an aggregate density count can't reconstruct that breakdown even in principle, let alone show an auditor a specific bean |
| Maturity / tooling | Low — niche architectures, weak edge-deployment tooling compared to YOLO/CNN classifiers |

**Pros:** Sidesteps the pixel-budget problem most directly — doesn't need to resolve individual beans cleanly to produce a count.
**Cons:** No audit trail is close to disqualifying given "certification evidence" is an explicit deliverable; ruled out for that reason alone.

### Option G: YOLO for detection only (class-agnostic) + CNN for classification (hybrid of A and B)
YOLOv8n finds every blob — trained **class-agnostic** ("object" vs background only, not per-defect-type) — replacing classical CV as the segmentation stage. Each detected box is then cropped and classified by the same CNN + OOD anomaly gate design as Option A. Detection and classification stay two separate models/stages, same as Option A's architecture; only the segmentation stage's *method* changes.

| Dimension | Assessment |
|---|---|
| Complexity | Medium — two models instead of one, but each is simpler than its Option A/B counterpart alone (class-agnostic detector has a trivial head; classifier is unchanged from Option A) |
| Labeling burden | Boxes needed for the detector, **but class-agnostic** (no per-defect-type box labels) — and bootstrappable almost for free from Phase 3's already-planned "auto-propose via classical segmentation, human-correct" workflow. The human-correction step already targets touching/merged blobs; that correction effort doubles as detector training data. Classifier stage still uses Option A's cheap crop labels, unchanged. |
| Edge throughput | Two forward passes per tile (detector, then classifier over crops) — more than Option A's near-free classical segmentation, less than Option B/C's heavier per-instance classification head. Still fits Jetson Orin Nano; detector head is smaller/faster than B/C's since it only predicts objectness, not defect class. |
| Handles touching/overlapping beans | Strong — inherits YOLO's actual strength, directly fixes Option A's named weakness |
| Foreign Matter / novel-anomaly detection | **Better than Option B**, not just equal to Option A: because the detector is class-agnostic, it only has to decide "is something here," never "what kind of thing is this" — so an SCA defect or Foreign Matter type nobody trained it on still gets detected as a blob and correctly reaches the classifier's OOD gate. Option B's closed-set class head doesn't have this property. |
| Certification audit trail | Strong — same as Option A, one crop + class + confidence per instance |
| Maturity / tooling | High — both halves (YOLOv8n, small CNN classifier) are individually mature; only the *combination* is custom, and it's a shallow integration (crop coordinates handed from one model to the other) |

**Pros:** Fixes Option A's one named weakness (touching beans) at low incremental labeling cost by reusing work Phase 3 already planned to do; keeps Option A's cheap classifier labels and OOD-gate design untouched; actually more robust to novel foreign objects than Option B because detection is class-agnostic.
**Cons:** Two models to train, tune, and keep in sync instead of one; slightly more edge compute than Option A; box-labeling tooling (even class-agnostic) is new work Phase 3 didn't originally scope, though it's additive to, not a replacement for, the crop-labeling already planned.

## Compute Estimate (Segmentation + Classification, per sample)

Rough estimates, not benchmarks — flagged as a Phase 4 action item to replace with measured numbers on real hardware. Purpose here is a same-yardstick comparison across options, not a latency guarantee.

**Assumptions:**
- 3,000 instances/sample (upper end of the plan's 2,700–3,000 estimate).
- 9 tiles/sample (3×3, representative of the plan's tiling approach — actual count set in Phase 2).
- Detector input: 640×640/tile (YOLO standard).
- Classifier input: 96×96/crop — right-sized for a small bean crop, not the 224×224 ImageNet default most published classifier FLOPs figures assume.
- GFLOPs below are published FP32 architecture specs (scaled to the input sizes above where the source figure uses a different resolution). All models are deployed INT8-quantized via TensorRT in practice, which runs faster than the FP32 FLOPs count implies — these numbers compare options against each other, they don't predict wall-clock latency on their own.
- Jetson Orin Nano 8GB spec ceiling: 40 TOPS INT8 (sparse). Real sustained throughput is always a fraction of that; latency estimates below lean on published community TensorRT benchmarks where available and are otherwise extrapolated (marked "est.").
- Model memory footprint is a non-issue across every option here — even the heaviest (YOLOv8n-seg + classifier) is a few MB INT8, trivial against 8GB. The binding constraint is latency/throughput, not memory.
- These estimates were computed assuming a small classifier output head; the plan has since moved from binary to full SCA multi-class output. This barely changes the numbers below — a multi-class head is a few extra output neurons on the same backbone, negligible FLOPs next to the convolutional backbone doing the real work. Table unchanged for that reason.

| Option | Segmentation compute | Classification compute | Total / sample | Est. latency / sample (Jetson Orin Nano) |
|---|---|---|---|---|
| A (current) | Classical CV, ~0 GFLOPs (CPU pixel ops, non-NN) | MobileNetV3-Small ≈12 MFLOPs/crop × 3,000 = **36 GFLOPs** | ≈36 GFLOPs | ≈3–5s (classifier-bound — 3,000 crop inferences dominate) |
| B (YOLOv8n detect) | YOLOv8n ≈8.7 GFLOPs/tile × 9 = 78 GFLOPs (also does classification) | — (combined) | ≈78 GFLOPs | ≈0.1–0.3s (only 9 inferences total, GPU-efficient at 640px) |
| C (YOLOv8n-seg) | YOLOv8n-seg ≈12.6 GFLOPs/tile × 9 = 113 GFLOPs (also does classification) | — (combined) | ≈113 GFLOPs | ≈0.15–0.4s |
| D (semantic seg) | Lightweight U-Net/DeepLab (MobileNet backbone) ≈25 GFLOPs/tile (est.) × 9 = 225 GFLOPs | — (combined, pixel-level) | ≈225 GFLOPs (est.) | ≈0.3–0.8s (est.) — moot, already disqualified on counting accuracy |
| E (one-class anomaly) | Reuses A's (~0) or G's (78 GFLOPs) front-end | Autoencoder/feature-distance ≈10–20 MFLOPs/crop × 3,000 = 30–60 GFLOPs | ≈30–140 GFLOPs depending on front-end | Similar profile to whichever front-end it's paired with, plus modest anomaly-scoring overhead |
| F (density regression) | CSRNet-style (VGG16-ish front end) ≈15–20 GFLOPs/tile (est.) × 9 = 135–180 GFLOPs | — (no per-instance stage) | ≈135–180 GFLOPs (est.) | ≈0.2–0.5s (est.) — moot, already disqualified on audit-trail grounds |
| **G (adopted)** | YOLOv8n class-agnostic ≈8.7 GFLOPs/tile × 9 = **78 GFLOPs** | MobileNetV3-Small ≈12 MFLOPs/crop × 3,000 = **36 GFLOPs** | ≈114 GFLOPs | ≈3.5–5.5s (detector ≈0.1–0.3s + classifier ≈3–5s — same classifier bottleneck as A) |

**The finding that matters:** every option with a separate per-instance classification stage (A, E, G) is bottlenecked by the same thing — 3,000 sequential/batched crop inferences — regardless of how good the upstream segmentation is. End-to-end options (B, C) skip that loop entirely and are 10–15x faster per the estimates above, because they classify during the single per-tile detector pass instead of per-instance afterward. Option G inherits Option A's classifier bottleneck, not Option B's speed — the detector swap fixes touching-bean accuracy, not throughput.

This is acceptable *only* because deployment is a manual QC station (confirmed earlier — operator triggers a capture, waits for a result), not a real-time conveyor. A few seconds per sample is a non-issue there. It would **not** be acceptable if the throughput requirement (still unconfirmed, Phase 1 blocker) turns out to demand many samples/minute or inline conveyor speed — at that point Option B's speed would outweigh its labeling-cost and anomaly-detection downsides, and this ADR's recommendation would need revisiting.

**Two implementation requirements this implies for Phase 4/5**, not previously called out:
1. The classifier must run **batched** (e.g. 32–64 crops/batch), not called once per instance — 3,000 unbatched calls would add multiple seconds of pure kernel-launch overhead on top of the compute above. The ≈3–5s estimate assumes batching; unbatched could be roughly 2x worse.
2. Benchmark actual per-sample latency on real Jetson hardware as soon as Phase 4 has a trained detector + classifier, and check it against whatever throughput number Phase 1 sets — don't wait until Phase 6 validation to discover a mismatch.

## Trade-off Analysis

The real fork isn't "current approach vs. YOLO" in the abstract — it's **where the labeling budget goes**, since that's the confirmed schedule bottleneck. Options B/C/F all trade cheaper *inference* architecture for a more expensive *labeling* task (boxes, masks, or dot-annotations vs. simple crop labels), on a project that already flagged labeling as the single biggest 3-month risk. Now that full SCA multi-class output is required rather than binary, this gap widened specifically for B and F — their box/point labels now need to carry the full category, not just accept/reject a box. That argues against switching off Option A/G on cost grounds even more strongly than before.

Option D is disqualified on structural grounds (undercounts touching beans, the exact failure mode this system can't afford). Option F is disqualified on audit-trail grounds (no per-instance evidence, a certification-deliverable requirement).

**Option G changes the calculus.** It was added after re-examining what actually made B costly: not "using YOLO" per se, but training YOLO to *also* carry the defect-classification burden in its class head, which is what forces expensive per-defect-type box labels. Strip that out — make the detector class-agnostic — and YOLO's touching-bean strength becomes available at close to Option A's labeling cost, since box-correction work overlaps almost entirely with Phase 3's already-planned human-correction step. G also turns out stronger than B on the anomaly requirement specifically, not just cheaper. On paper G dominates both A (fixes its one weakness) and B (cheaper labels, better open-set behavior) at the cost of running two models instead of one — a real but modest integration cost, not a schedule-shaped one.

The previously-strongest challenger, **B (YOLOv8n end-to-end)**, is now dominated by G for this project — there's no dimension where B beats G except "one model instead of two," which isn't a Phase-1-stated requirement. Option E remains the most interesting long-term direction structurally (open-set by construction) but still isn't mature enough on this team's timeline to be the v1 bet; G gets most of E's anomaly benefit for free as a side effect of being class-agnostic, without E's custom training loop.

## Decision

**Revise the v1 pick from Option A to Option G**, pending confirmation: YOLOv8n as a class-agnostic detector (segmentation stage) + the already-designed CNN classifier and OOD anomaly gate (classification stage, unchanged from Option A). This proactively removes the touching-bean risk instead of deferring it to a mid-project fallback trigger, and the added cost — box-correction tooling layered onto Phase 3's existing auto-propose/human-correct workflow — is incremental, not a new phase.

Practical adjustment this implies to the project plan: Phase 3's "auto-propose per-blob crops via classical segmentation, human-correct" step now needs its correction output saved in box form (for the detector) alongside crop form (for the classifier) — same human effort, extra export format. Phase 4 gains a small-scope YOLOv8n class-agnostic detector training step ahead of the classifier training that was already planned there.

Do not adopt C, D, or F for this project — their trade-offs are dominated by A/B/G for this specific problem (dense small-object counting with an audit-trail requirement).

**This changes a decision already reflected in the committed plan — confirm before Phase 2/3 tooling is built around it, since Phase 3's labeling workflow is the piece that shifts.**

**Addendum:** the classifier's output taxonomy was later revised from binary (good/bad) to the full SCA multi-class taxonomy, shipped in this version rather than deferred — see [defect_standard.html](../standard/defect_standard.html) and the project plan Context. This doesn't change the Decision above: the detector was always class-agnostic regardless of what the classifier predicts, so Option G's core architecture is unaffected. It does strengthen the case for G over B specifically (see Trade-off Analysis) — B's box labels now need full-category detail, which was exactly the cost G was designed to avoid.

**Addendum 2 — Option B empirical trial before committing to Stage B:** Option G is still the adopted architecture; this doesn't reopen the decision above. But before spending build time on Stage B (a second model, its own training loop, its own OOD-embedding gate), Option B is being trial-run cheaply first — same manifests, same real/synthetic split, just `--class-mode multiclass` instead of `agnostic` on the same build scripts (see [MODEL_DEV_PLAN.md](MODEL_DEV_PLAN.md) execution-order note). Two things changed since this ADR's original Option B assessment that make the trial worth running:

- **The labeling-burden objection (row above, "highest cost driver") mostly didn't materialize.** `manifest.csv` was already designed to collect full-category ground truth regardless of which architecture consumes it (see this ADR's first addendum) — so building Option B's multi-class label files cost a `--class-mode` flag on already-written scripts, not a second labeling pass. The cost that was real — QC staff time on fresh box-level category annotation — never had to be paid, because the box source (`coffee-bean-defect.v3i.yolov8`) and the paste-crop pools already carried resolvable categories.
- **The open-set weakness (row above, "weak by default") is unchanged and still the deciding risk.** If Option B is adopted, it still needs *some* answer to novel Foreign Matter types beyond the trained class set — most likely the low-max-confidence + high-objectness heuristic noted in this doc's earlier discussion, not the clean embedding-distance gate designed for G's dedicated classifier. This is explicitly re-tested (not assumed away) by running Option B against the same withheld-Foreign-Matter-type check MODEL_DEV_PLAN.md step 7 defines for G.

**Decision rule, not a re-vote**: if Option B clears its per-class recall gate (Category 1 + Foreign Matter near-zero false-negative, same standard as G's classifier) on the real test set, Stage B is skipped — one model, not two, and this ADR's Decision is superseded by that outcome. If it misses the gate, Option G's Stage B proceeds exactly as originally decided here, using the already-built agnostic detector data — no time lost either way, since both data trees were built in parallel from the same source manifests.

**Resolved**: Option B missed the gate. `lib/diagnose_detection_vs_classification.py` found all 5 Category 1 classes (`full_black`, `full_sour`, `dried_cherry_pod`, `fungus_damaged`, `severe_insect_damage`) at 0% correct recall on the real test set — localization was fine (87.8% localization-only recall) but classification wasn't, which also confirms this ADR's original "weak by default" open-set concern was the right thing to worry about, just showing up as a classification failure before it ever reached the open-set case. Option G proceeds: the agnostic Stage-A detector is trained (`artifacts/models/detector/one_class/yolov8n_optiong_coco_baseline_best.pt`, test mAP50-95=0.6096 — beating a second candidate fine-tuned from Option B's own checkpoint by a near-tied 0.0020, see `3_training/detector/1_train_detector.ipynb`), and Stage B (the CNN classifier) is now the active work per MODEL_DEV_PLAN.md.

## Brainstormed New Approach (v2 / post-launch candidate)

**Prototype-embedding detector: merge detection, classification, and the anomaly gate into one model instead of three pipeline stages.**

Train a single lightweight anchor-free detector (YOLOv8n-class backbone) with two heads sharing one backbone pass per tile:
1. A standard box/objectness head — finds every blob (bean or foreign object), same as Option B.
2. An embedding head (metric-learning, trained with a triplet/contrastive loss) instead of a softmax classification head — outputs a feature vector per detected instance.

At inference, classify each instance by **nearest-prototype distance** in embedding space, where prototypes are class centroids (good bean, each confirmed SCA Category 1/Category 2 defect type, each confirmed Foreign Matter sub-type) computed from labeled examples — not learned as fixed decision boundaries:
- Close to the good-bean prototype → good.
- Close to a known defect/Foreign Matter prototype → that SCA class.
- Far from every prototype → **anomaly**, automatically, as a geometric property of the embedding space rather than a bolted-on heuristic gate (this is Option E's core idea, fused into Option A/B's detector instead of living as a separate stage).

**Why this is worth a v2 slot specifically for this project:**
- **Directly attacks the labeling bottleneck.** Adding a new SCA defect type or Foreign Matter sub-type later means computing one new centroid from a handful of examples — not relabeling a dataset and retraining a closed-set classifier head. Given labeling was independently flagged as the top schedule risk in the base plan, this is the single highest-leverage change to how the system evolves post-launch, and it's a natural fit for expanding taxonomy coverage as the confirmed SCA class list grows post-launch.
- **Collapses three pipeline stages into one model / one forward pass** — segmentation, classification, and the anomaly gate all come from the same embedding space, which should also help edge throughput on the Jetson vs. today's segment-then-crop-then-classify loop.
- **Keeps the audit-trail requirement** — still one box + one embedding + one nearest-prototype decision per instance, fully inspectable.

**Why it's not the v1 pick:** it's the least mature option in this document — needs a custom metric-learning training loop, prototype-threshold calibration, and more ML engineering judgment than any off-the-shelf option above. That's a bad trade against a 3-month clock with zero existing data. Right timing is after v1 ships and the team has real labeled data and a working baseline to fall back on — proposed as the first item to evaluate in the "post-launch phase 2" already named in the base plan's risk notes.

## Consequences

- v1 pipeline is now YOLOv8n (class-agnostic detector) + **full SCA multi-class** CNN classifier, not Option A's original classical-CV segmentation — the project plan already reflects this.
- Phase 3 labels were already collected at full SCA-category granularity; the classifier now trains directly on that output instead of collapsing it to binary — no relabeling needed for this scope change, just a different training-time target.
- Phase 2/3 validation should explicitly log the touching-bean failure rate to confirm Option G's detector swap was worth its integration cost.
- Post-launch roadmap gets one more named candidate (prototype-embedding hybrid) to evaluate once v1 data exists, ahead of any decision to invest further ML engineering effort.
- Option B trial data (`data/processed/detector_multiclass/`, `data/synthetic/detector_scenes_multiclass/`) now exists in parallel with Option G's — built from the exact same source manifests via a `--class-mode` flag, not a separate labeling effort. Stage B (classifier) is now conditional on this trial's outcome, not automatic.

## Action Items

1. [ ] Set Category 1/Foreign Matter recall as the headline accuracy metric in Phase 1's target-setting, not overall accuracy or F1 — Specialty's zero-Category-1-defect threshold makes this the number that actually determines certification fitness for every option in this document, current pick included.
2. [ ] During Phase 3, measure classical segmentation's failure rate on touching/overlapping beans (as the Phase 3 bootstrap tool) — this motivated the Option G detector swap; confirm it was the right call once real plate photos exist.
3. [ ] During Phase 4, measure the trained YOLOv8n detector's recall on the same touching/overlapping-bean cases and confirm it materially beats classical segmentation — this is the number that justifies Option G's added integration cost over Option A.
4. [ ] Confirm the throughput requirement in Phase 1 (samples/hour) explicitly against Option G's ≈3.5–5.5s/sample compute estimate — if the factory needs conveyor-speed throughput rather than a manual QC station's pace, revisit this ADR before Phase 4 locks in the two-model design.
5. [ ] Phase 4: implement classifier inference as batched, not per-instance, and benchmark real per-sample latency on the actual Jetson Orin Nano as soon as a trained detector + classifier exist — replace this section's estimates with measured numbers.
6. [ ] Revisit this ADR post-launch with real labeled data to scope a v2 evaluation of the prototype-embedding hybrid.
7. [ ] Train Option B's multi-class YOLOv8n on `data_real_synthetic.yaml` under `detector_multiclass/`, measure per-class recall on the real test set, and record the decision (Stage B skipped, or proceeds on Option G) — see MODEL_DEV_PLAN.md 3a/4a.
