Face Shape Recognition — Salam Beauty (Research Archive)
Status: Research archive (December 2026). Not production-validated or independently reproducible from this repository alone.

This repository preserves selected, original Python source files from the Salam Beauty five-class facial-shape classification research project. It covers facial landmarks, handcrafted feature extraction, candidate classifiers, dataset integrity checks, and historical evaluation scripts.
Task and labels
heart · oblong · oval · round · square
What is included
- services/: historical 27-, 105-, and 129-feature prediction code, plus a Haar/LBF facial-landmark service.
- research/: seven historical scripts for feature reconstruction, duplicate/leakage investigations, training-manifest cleaning, train-only model comparison, and label-quality review.
- requirements.txt: snapshot of selected package versions reported from the historical backend Docker environment; this is not a fully independently validated environment lockfile.
- docs/: study status, reproducibility requirements, and publication precautions.
The source files were copied without algorithmic changes, so hardcoded /app/... and /benchmark/... paths have been preserved for provenance. They are not out-of-the-box portable scripts.
Evidence and limitations
Historical project handover notes report a calibrated 129-feature balanced accuracy of approximately 0.768 on an original reference split. This is not a verified independent five-class test result. The reported EfficientNet-B0 provisional validation accuracy was approximately 0.5421 on 795 validation images, with selection and data-integrity limitations. The EfficientNet training implementation and model weights are not included in this archive. Do not compare these numbers as if they came from equivalent independent test sets.

The UCF selfie resource used in historical work covered only three of the five desired classes. Duplicate/near-duplicate leakage and label consistency were investigated; five-class generalization remains unverified. See [RESEARCH_STATUS.md](docs/RESEARCH_STATUS.md).
Run status
No one-command demo is provided. The supplied archive does not contain trained .joblib artifacts, the OpenCV Haar/LBF model resources, input datasets, manifests, feature caches, or full application environment. Some research scripts execute at import/startup and may write outputs; do not run them without reviewing their required inputs and output paths.

For reproducibility requirements see [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). For safe-publication guidance see [PUBLICATION_CHECKLIST.md](docs/PUBLICATION_CHECKLIST.md).
Validation performed for this archive
All 12 supplied Python files passed AST syntax parsing. This does not demonstrate runtime success, scientific validity, independence of data splits, or security. A lightweight pattern scan did not identify obvious credential strings; manual review and repository secret scanning are still required.
Data, models and third-party assets
No facial images, datasets, model weights, API keys, or proprietary OpenCV landmark/cascade assets are included. Obtain any required external artifacts from their legitimate distributors only after reviewing their licensing and privacy terms. Never unpickle untrusted .joblib files.
License
The repository currently includes an MIT LICENSE file. The repository owner must confirm authority to license all published source code under those terms, and must review third-party components and contributor rights separately. The MIT license does not automatically grant rights to external datasets, images, or model artifacts.
