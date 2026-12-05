# Research status and interpretation

## Scope
Five-class facial shape classification: Heart, Oblong, Oval, Round, Square. This package consists of **historical source snapshots**, not a validated production release.

## Reported historical metrics (not independently reverified here)

| Experiment | Historical reported result | Critical interpretation |
| --- | --- | --- |
| Calibrated 129-feature candidate | Balanced accuracy ≈ 0.768 | Original reference split; **not** accepted as independent five-class generalization evidence. |
| EfficientNet-B0 D20-X7-V2 | Provisional validation accuracy ≈ 0.5421, balanced accuracy ≈ 0.5422, macro-F1 ≈ 0.5420 on 795 images | Provisional validation was used in selection, with unresolved label/data-integrity concerns; not an independent test. Training scripts and checkpoint not supplied. |

Other metrics for the 105-feature candidate should **not** be asserted without accompanying, independently checked reports, split definitions, and code provenance.

## What the included scripts establish

The code documents specific *procedures* and expected inputs, not proof they succeeded when rerun. `d20g_clean_manifest.py` explicitly expects 5,000 manifest rows and 3,986 retained training rows; its counts are assertions in historical code and require original manifests to verify independently. `d20s_model_comparison.py` checks for 3,177 training rows and operates on cached extracted features; it is a train-only comparison, not a held-out five-class test.

Historical notes describe Niten near-duplicate audits and a mismatch between the three UCF labels and the five target labels. Evaluation on only UCF classes does not establish performance on Oblong and Square.

## Research still required

1. Provenance, use rights, and split-independent labeling of a full five-class dataset.
2. Duplicate and near-duplicate leakage audit across any proposed train/validation/test boundary.
3. Rebuild and verify full model-training inputs, model weights, dependencies and preprocessing determinism.
4. Pre-register decision thresholds and evaluate once on a genuinely untouched, adjudicated, five-class test set.
5. Report per-class precision/recall, confusion matrix, failure rate, uncertainty and robustness (lighting, pose, detector errors, demographic coverage as appropriate).

No clinical, identity, or objectively definitive face-shape inference claims are made.
