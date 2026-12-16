# Labeling

Labels every bean crop against the **SCA Green Coffee Classification taxonomy** defined in [`1_planning/standard/defect_standard.html`](../standard/defect_standard.html): good bean, each confirmed Category 1 (Primary) defect type, each confirmed Category 2 (Secondary) defect type, each confirmed Foreign Matter sub-type. **This is the classifier's direct training target now — not a binary good/bad label.** Exact class list is blocked on the Phase 1 checklist in `defect_standard.html` (which Category 1/2 defects and Foreign Matter sub-types this factory actually sees).

**Target grade is Specialty, which allows zero Category 1 defects.** Category 1 and Foreign Matter labels carry more weight than their volume suggests — a mislabeled Category 1 crop (labeled good when it's actually a defect, or vice versa) teaches the classifier the wrong thing on exactly the class where a mistake matters most. Have a second labeler spot-check Category 1/Foreign Matter labels specifically; don't apply the same review rate uniformly across all classes.

## Process

1. Capture plate photo (`data/raw/`).
2. Run classical segmentation to auto-propose per-blob **boxes** (bootstrap role — production segmentation is YOLOv8n, trained on this same output, see [ADR-001](../design/ADR-001-classification-method-comparison.html)).
3. Human-correct proposed boxes (missed/merged beans, missed foreign matter).
4. Label each crop against the confirmed SCA class list using a labeling tool (e.g. Label Studio) configured with SCA's own category names.
5. Export in two forms from the same corrected pass: box coordinates (trains the YOLOv8n detector) and cropped images (trains the classifier) into `data/labeled/`, split into `data/processed/{train,val,test}` **by sample/plate, not by individual bean**, to avoid leakage between splits.

## Target

≥3,000–5,000 labeled bean crops across the confirmed defect classes, plus ≥300–500 Foreign Matter crops across confirmed sub-types, for the 3-month build (see project plan risk notes — reduced from the 5–10k ideal to fit the timeline; keep collecting post-launch). Class imbalance toward "good" is expected and fine — Category 1 defects and Foreign Matter should be rare in real samples; don't force artificial balance, but **every confirmed class needs a real floor (aim for at least ~30-50 examples/class), not just "more than zero."** Training a stable per-class head is a harder data requirement than the earlier binary plan assumed — a class with 3-4 examples total won't train reliably no matter how the rest of the dataset looks.
