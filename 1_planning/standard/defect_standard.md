# Defect Standard — SCA Green Coffee Classification, Specialty Grade

> Formatted, easier-to-read version: [defect_standard.html](defect_standard.html). This `.md` file is the diff-friendly source — keep both in sync when editing.

**Target standard confirmed:** SCA (Specialty Coffee Association) Green Coffee Classification System (Green Arabica), **Specialty grade specifically** — this is the project's actual purpose, not a placeholder or one of several tiers under consideration. Every doc in this repo speaks in SCA's own terms (defect categories, full-defect-equivalents, Specialty's thresholds), not a generic good/bad label.

**What "Specialty" means for this system, in one line:** zero Category 1 (Primary) defects and no more than ~5 Category 2 full-defect-equivalents (exact figure to verify) per reference sample — the strictest of SCA's tiers, with no tolerance band on Category 1. Every design choice downstream (label taxonomy, OOD gate defaulting conservative, category-sliced recall targets) exists to hit that zero-tolerance bar — and as of this revision, **the classifier itself trains and outputs the full SCA category**, not a binary collapse. No more binary-v1/multiclass-v2 split. See "Scope, stated plainly" below.

**Scope, stated plainly (revised):** Earlier drafts of this project shipped v1 as a binary (good/bad) classifier and deferred full SCA-category output to a "v2 enhancement." **That's no longer the plan.** The classifier trains directly on the full SCA taxonomy from the start: good, or a specific Category 1 type, or a specific Category 2 type, or a specific Foreign Matter sub-type (the confirmed subset from Phase 1). Labels were already being collected at this granularity regardless (no change to Phase 3 labeling), so this mainly changes what the *model* and the *aggregation/report layer* do with them — multi-class prediction, not a collapse to bad. That also means the full-defect-equivalent score and Specialty grade pass/fail (previously described as "v2 scope" throughout this document) are now in scope for this version — every mention below of "the system reports the full-defect-equivalent score" should be read as **shipped**, not deferred.

> **Numeric values below (defect-equivalent weights, grade thresholds, reference sample size) are stated from general industry knowledge of the SCA protocol and are structurally reliable, but must be verified word-for-word against the current official SCA Green Coffee Classification handbook before being hard-coded into grading logic or cited in a certification submission** — except Severe Insect Damage's 5:1 ratio, which is now confirmed. This is a named Phase 1 action item, not a footnote — see checklist below.

## How SCA grading actually works (why this isn't a simple % good/bad)

SCA grading is a **weighted defect-equivalent count against a reference sample**, not a raw percentage of good vs bad beans. Defects are split into two categories of severity, and category matters as much as count:

- **Category 1 (Primary) defects** — severe, each occurrence counts as **1 full defect**, with one confirmed exception: Severe Insect Damage counts at **5 occurrences = 1 full defect**, not 1:1 (see table below). Presence of *any* Category 1 full defect caps the achievable grade (Specialty grade requires **zero** Category 1 full defects).
- **Category 2 (Secondary) defects** — less severe, several occurrences are needed to equal **1 full defect equivalent** (e.g. it takes multiple partial-black beans to equal one full defect, not one-for-one).

The sample is graded by summing full-defect-equivalents across both categories and comparing the total against fixed thresholds per grade tier. Reconstructing that score requires knowing *which defect category* each bad bean fell into — a binary bad-count alone can't produce it after the fact. That's exactly why the classifier trains directly on full SCA-category labels (see "Scope, stated plainly" above): the category output isn't just an evaluation aid anymore, it's what the model predicts, and what the aggregation layer sums into the full-defect-equivalent score.

## Category 1 — Primary defects

1 occurrence = 1 full defect, **except Severe Insect Damage at 5:1 (confirmed)**.

| Defect | Description | Ratio to 1 full defect |
|---|---|---|
| Full Black | Bean fully blackened (over-fermentation / defective processing) | 1:1 |
| Full Sour | Bean fully discolored red/brown/yellow from fermentation defect | 1:1 |
| Dried Cherry / Pod | Whole dried cherry still attached, never hulled | 1:1 |
| Fungus Damaged | Visible mold/fungal damage | 1:1 |
| Foreign Matter | Any non-coffee material — stones, sticks, husk, metal, plastic, insects, etc. | 1:1 |
| Severe Insect Damage | Heavy insect boring/damage | **5:1 (confirmed)** |

**Why the 5:1 exception matters for the zero-tolerance rule:** Specialty requires zero Category 1 *full defects*, not zero Category 1 *occurrences*. Since every other Category 1 type is 1:1, that distinction doesn't normally matter — one occurrence is already one full defect. Severe Insect Damage is the one case where it does: up to 4 severely insect-damaged beans in a sample contribute 0 full defects on their own (the 5th tips it to 1), so a handful of them alone doesn't yet fail Specialty the way a single Full Black bean would. Validation targets (Phase 4/6) should treat this type's recall threshold accordingly rather than assuming every Category 1 type fails at n=1.

## Category 2 — Secondary defects (multiple occurrences = 1 full defect equivalent; exact ratios to verify)

| Defect | Approx. ratio to 1 full defect (verify) |
|---|---|
| Partial Black | ~3:1 |
| Partial Sour | ~3:1 |
| Parchment (hull remnant attached) | ~5:1 |
| Floater (low-density, faded bean) | ~5:1 |
| Immature / Unripe (Quaker) | ~5:1 |
| Withered | ~5:1 |
| Shell | ~5:1 |
| Broken / Chipped / Cut | ~5:1 |
| Hull / Husk fragment | ~5:1 |
| Slight Insect Damage | ~10:1 |

## Grade tier — Specialty (confirmed target; structure confirmed, exact thresholds to verify)

| Grade | Category 1 defects | Category 2 full-defect-equivalents (max) |
|---|---|---|
| **Specialty (target)** | **0** | **~5** |
| Premium (reference only, not the target) | 0 | ~8 |
| Exchange / Below Standard / Off-Grade (reference only, not the target) | increasing tolerance | higher, tiered |

Premium/Exchange rows are kept here only as reference points for reading the Specialty numbers in context — this project targets **Specialty only**, that decision is closed. The full-defect-equivalent score the system computes is always compared against this fixed Specialty threshold, not a variable to configure per buyer.

**Why zero tolerance on Category 1 is the number that matters most:** every other accuracy question in this project (Category 2 ratios, overall %good/bad) has real slack — a few full-defect-equivalents of headroom either way doesn't change the outcome. Most of Category 1 doesn't have that slack: one false negative (a Full Black, Full Sour, Dried Cherry/Pod, Fungus Damaged, or Foreign Matter item classified as good) is enough, on its own, to make a sample that should fail Specialty appear to pass it — these five are 1:1, so a single miss is a single full defect. Severe Insect Damage is the sole exception (5:1, confirmed above) — a little more slack there, but still the type this system should err conservative on, not casual about. Category 1/Foreign Matter recall is therefore this system's single most important accuracy metric — see the project plan Phase 1/4/6 and [ADR-001](../design/ADR-001-classification-method-comparison.html) for how this propagates into validation targets.

## Reference sample size — now a v1 blocker

SCA's physical-defect assessment protocol uses a reference sample smaller than this project's 0.5kg (500g) capture — commonly cited as 300g or 350g depending on source/protocol version (verify exact figure). **A defect-equivalent count from a 500g sample cannot be compared directly against SCA's fixed thresholds, which are defined per the smaller reference weight.** This used to be deferred on the reasoning that v1's binary %good/bad was scale-invariant and didn't need it — that reasoning no longer applies now that v1 computes the full-defect-equivalent score directly. Needs a decision before the score can be called certification-grade:

1. **Sub-sample**: physically draw the SCA reference weight (e.g. 300g) out of the captured 500g and grade only that sub-sample against SCA thresholds, while the full 500g still feeds the simple %good/bad the factory floor wants.
2. **Scale and normalize**: grade the full 500g, then scale the defect-equivalent count down by the ratio (reference weight / 500g) to get an SCA-comparable score. Simpler pipeline-wise, but a scaled estimate is weaker evidence in a certification submission than grading the actual reference weight.

## Scope boundary — what this vision system can and can't certify

Specialty grade determination also depends on:
- **Cup quality (sensory cupping score)** — Specialty requires **80+ points on the 100-point SCA cupping scale**, tasted and scored by a certified cupper/Q-grader. Not something a camera can assess. **Out of scope for this project.** The vision system certifies the *physical/visual defect* half of Specialty grading only; a lot still needs a passing cupping score, separately, before it's actually Specialty.
- **Moisture content** — Specialty requires green coffee moisture in a defined band (commonly cited 10–12%, verify against current handbook), measured by a moisture meter, not a camera. **Out of scope for this project.**
- **Screen size (bean size, sieve-graded, e.g. Screen 18/17/16)** — Specialty requires size uniformity (a defined % of the sample within one screen size), a mechanical sieve measurement, not inherently a defect. **Out of scope for v1.** Worth noting as a low-effort future extension: since the imaging rig already measures bean pixel size for the pixel-budget calibration, a rough screen-size estimate could be derived from the same data later with modest added work — not in v1 scope, flagged for the post-launch roadmap only.

**Net effect:** this system's "pass" is a necessary-but-not-sufficient gate on Specialty certification. It answers "does the physical/visual defect count clear Specialty's threshold?" — cupping, moisture, and screen size still have to pass independently. Don't let the vision system's report be read, on its own, as "this lot is Specialty" — it's "this lot clears the physical-defect half of Specialty."

## Mapping to project output

The classifier's own prediction is the full SCA category: good, or a specific Category 1 type, or a specific Category 2 type, or a specific Foreign Matter sub-type — plus an anomaly-gate flag for anything unrecognized (treated conservatively as Foreign Matter/Category 1 pending human review). Aggregation produces two numbers from that same per-instance output, not two different models:

- **Factory-floor report:** rolled-up %good/bad (everything non-good counted into bad) — the simple summary the original ask wanted.
- **SCA-relevant score:** full-defect-equivalent count (Category 1 weighted 1:1 except Severe Insect Damage at 5:1, Category 2 weighted per its SCA ratio), normalized to the SCA reference sample weight once that's resolved (see above), compared against the Specialty threshold for a pass/fail. This is the number that actually carries certification weight, and it's computed at inference time, per sample — not a deferred capability.

## Checklist (all v1-blocking now — no separate deferred list)

- [x] ~~Confirm target grade tier~~ — confirmed: **Specialty**.
- [ ] Confirm which Category 1/Category 2 defect types and Foreign Matter sub-types actually show up on this factory's floor — this is now the direct class list the model trains on, not just a labeling taxonomy.
- [ ] Confirm cupping and screen-size are explicitly out of scope for this system (recommended default — confirm rather than assume before certification submission).
- [ ] Define throughput requirement (samples/hour), accuracy target vs manual/certified grading, acceptable false-accept/false-reject rates — separately for Category 1/Foreign Matter (near-zero false-negative tolerance, the system's primary accuracy gate) vs. Category 2/overall (real slack).
- [ ] Pull the exact defect-equivalent ratio table and grade thresholds from the current official SCA Green Coffee Classification handbook — the ratios and thresholds above are structurally correct but numerically unverified, **except Severe Insect Damage's 5:1 ratio, now confirmed**. No longer deferrable — the score computed from these numbers ships in this version.
- [ ] Confirm exact SCA reference sample weight (300g vs 350g vs other, per current protocol version) and decide sub-sample vs scale-and-normalize for the 500g-capture mismatch — now blocks the full-defect-equivalent score being certification-grade, not a later concern.
- [ ] Verify Specialty's exact Category 2 full-defect-equivalent ceiling (commonly cited ~5, confirm against current handbook) and moisture/screen-size bands — the latter two remain out of scope for the vision system entirely, but the factory needs them for the parts of certification this system never covers.
