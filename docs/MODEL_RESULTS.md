# Model Results — Salam Beauty

**Status:** Historical research records, December 2026. **Not independently verified** and **not suitable as production performance claims**.

## Scope

The target is five-way facial-shape classification: `heart`, `oblong`, `oval`, `round`, and `square`.

## Reported results and evidentiary status

| Approach | Reported metric | Evaluation basis | Interpretation |
| --- | --- | --- | --- |
| 27-feature SVM baseline | Not verified for this archive | Historical model source is included; corresponding evaluation report is not | No performance claim |
| 105-feature calibrated candidate | Not verified for this archive | Historical predictor source is included; a traceable evaluation report and split definition are not supplied | No performance claim |
| 129-feature calibrated candidate | Balanced accuracy **approximately 0.768** | Historical original reference split (from project handover records) | **Not** a verified independent five-class test |
| EfficientNet-B0 (`D20-X7-V2`) | Accuracy **approximately 0.5421**; balanced accuracy **approximately 0.5422**; macro-F1 **approximately 0.5420** | Provisional validation set of **795 images**, from historical records | **Not** an independent test; the validation set informed model selection, with unresolved data-integrity/label concerns |

**Do not rank these approaches by the values above.** They do not represent matched evaluations on the same independently adjudicated test split. A historical figure of approximately 0.77 for the 105-feature model was mentioned in earlier project discussions, but is deliberately omitted pending traceable supporting artifacts.

## What the published code does—and does not—establish

- `services/face_shape_ml_predictor.py` and candidate modules preserve historical prediction implementations; loading the predictors requires external model artifacts (`.joblib`) and face-detection/landmark resources that are **not** included.
- `research/d20g_clean_manifest.py` contains historical manifest-cleaning logic and expected counts. Embedded assertions are **not** independent confirmation of the original dataset.
- `research/d20h_near_duplicate_audit.py` preserves a near-duplicate investigation procedure; original manifests and image data are required to rerun it.
- `research/d20s_model_comparison.py` implements a **train-only** feature-based comparison; it is **not** evidence for independent held-out model performance.
- `research/v30_confirmed_leakage.py` and `research/v31_leakage_impact.py` preserve leakage-related analysis scripts; their underlying inputs and produced reports are not part of this repository.
- The EfficientNet-B0 training code and trained checkpoint are **not** in this repository. Its historical figures cannot be reproduced from this archive alone.

## Dataset and validity limitations

- The historical UCF Selfie resource covered only **three** target labels (`heart`, `oval`, `round`), so it cannot establish generalization across all five classes.
- Duplicate and near-duplicate images, split leakage, and uncertain class labels were material concerns in the historical investigation.
- Model-selection reuse of provisional validation data limits the evidentiary value of those metrics.
- There is no independently adjudicated, untouched five-class test evaluation documented in the published materials.

## Requirements for a defensible future comparison

1. Document dataset provenance, licensing, label definitions, and independent annotation quality.
2. Identify and remove exact and perceptual duplicates *across* train, validation, and test partitions before fitting or selection.
3. Restore preprocessing, weights, source versions, dependency lockfiles, random seeds, and complete experiment logs.
4. Select models and thresholds without consulting the locked test set.
5. Run one consistent five-class evaluation and publish class counts, confusion matrix, per-class precision/recall/F1, balanced accuracy, failure/abstention rate, and uncertainty estimates.

## Provenance and related documents

This report summarizes **historical handover records** and the selected source snapshots already published in this repository; the underlying prediction logs, dataset files, independently reviewed labels, and model checkpoints were **not** provided for numerical re-verification.

See [Research Status](RESEARCH_STATUS.md) and [Reproducibility](REPRODUCIBILITY.md). **No claim of real-world, clinical, biometric identity, or production suitability is made.**
