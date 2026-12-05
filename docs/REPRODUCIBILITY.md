# Reproducibility and missing prerequisites

## Known environment
Historical backend environment reported Python **3.12.14** and selected installed package versions in `requirements.txt`. A `pip check` on that running environment reported no broken requirements; **this does not establish successful clean installation on Windows or reproduction of model results**. Python 3.11 was not compatible with the pinned NumPy version in the prior Windows test. Use an isolated Python 3.12+ environment to test only after auditing dependency/platform compatibility. Do not alter the original containers.

## Predictor sources (`services/`)

These import `services...` modules and depend on unavailable files. Original paths are kept verbatim:

- `/app/models/face_shape_ml/face_shape_svm_27_v1.joblib`
- `/app/models/face_shape_ml/face_shape_105_region_calibrated_candidate_v3.joblib`
- `/app/models/face_shape_ml/face_shape_svm_129_internal_local_candidate_v1.joblib`
- `/app/models/face_shape_ml/face_shape_129_internal_local_calibrated_candidate_v2.joblib`
- `/app/models/opencv/haarcascade_frontalface_default.xml`
- `/app/models/facemark/lbfmodel_68.yaml`

Missing checkpoints mean prediction functionality is **not runnable** from this repository alone. `joblib.load` deserializes Python objects: only load models from a trusted provenance.

## Research sources (`research/`)

The scripts use historical, absolute paths under `/app` and `/benchmark`, including training/test CSV records, image manifests, review annotations, `.npz` landmark / embedding caches, original images and generated outputs. They are tightly coupled to the specific experiments and several execute immediately (and may write new outputs) when invoked. Treat them as audit snapshots, not generic CLIs. **Do not run them against production data or automatically fetch facial datasets.**

- `v25_reconstruct_129.py`: requires `/app/face_shape_landmark_representation_v1.npz` and the 129-feature service.
- `v30_confirmed_leakage.py`, `v31_leakage_impact.py`: require historical train/test CSVs and review records; the latter also invokes OpenCV and model methods.
- `d20g_clean_manifest.py`, `d20h_near_duplicate_audit.py`: require existing dataset-audit output manifests.
- `d20s_model_comparison.py`, `d20t_label_quality_review.py`: require train manifests, cached feature arrays and, for label review, image files.

## Safe syntax-only check

From the root folder, with a Python interpreter available:

```python
import ast
from pathlib import Path
for file in Path('.').rglob('*.py'):
    ast.parse(file.read_text(encoding='utf-8-sig'), filename=str(file))
print('Syntax parsed; no scripts executed')
```

This deliberately does **not** attempt model inference or experiment replay.
