# 🧠 Face Shape Recognition — Salam Beauty

### Research Archive | Five-Class Facial Shape Classification

![Status](https://img.shields.io/badge/Status-Research%20Archive-orange)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Research](https://img.shields.io/badge/Research-Machine%20Learning-purple)

**Status:** Research Archive — December 2026

> ⚠️ **Research Disclaimer**
>
> This repository documents experimental machine-learning approaches to facial shape classification. It is not production-validated, and the reported results should not be interpreted as independently verified real-world performance.
>
> The repository preserves selected source code and research documentation. Trained model weights, original datasets, and a fully reproducible execution environment are not included.

---

## 📑 Table of Contents

- [Overview](#overview)
- [Research Objectives](#research-objectives)
- [Classification Categories](#classification-categories)
- [Methodology](#methodology)
- [Experimental Results](#experimental-results)
- [Dataset Integrity and Limitations](#dataset-integrity-and-limitations)
- [Repository Structure](#repository-structure)
- [Dependencies](#dependencies)
- [Execution and Reproducibility](#execution-and-reproducibility)
- [Research Documentation](#research-documentation)
- [License](#license)

---

## 🔍 Overview

**Salam Beauty** is a machine-learning research project exploring automated facial shape classification using geometric facial features, facial landmarks, and deep-learning methods.

The research investigates feature representations, classification algorithms, dataset reliability, and limitations affecting predictive performance.

The project includes historical implementations and experiments involving:

- Facial detection and landmark extraction
- Geometric feature engineering
- Support Vector Machine (SVM) classification
- Feature-based classification with 27, 105, and 129 features
- Probability calibration
- EfficientNet-B0 deep-learning experiments
- Dataset auditing and duplicate detection
- Evaluation methodology and data-leakage analysis

The primary objective is to investigate the feasibility and reliability of five-class facial shape classification.

---

## 🎯 Research Objectives

The project explores the following research questions:

1. Can facial geometry provide useful information for facial shape classification?
2. How do different geometric feature representations affect classification performance?
3. What limitations arise from facial landmark detection and image quality?
4. How do duplicate images, inconsistent labels, and dataset leakage influence evaluation results?
5. Can deep-learning approaches improve upon feature-based classification under sufficiently reliable evaluation conditions?

---

## 🧩 Classification Categories

The research uses five target facial shape categories:

| Class | Label |
|---|---|
| Heart | `heart` |
| Oblong | `oblong` |
| Oval | `oval` |
| Round | `round` |
| Square | `square` |

These categories represent the project's experimental classification taxonomy, not objective or clinically validated facial measurements.

---

## 🔬 Methodology

### 1. Facial Detection and Landmark Extraction

The historical pipeline uses OpenCV-based face detection and facial landmark estimation.

Components investigated include:

- Haar Cascade face detection
- LBF facial landmark estimation
- Alternative face detection approaches
- Facial geometry normalization

### 2. Geometric Feature Engineering

Different feature representations were investigated.

**27-feature representation**

A baseline representation using handcrafted geometric facial measurements.

**105-feature representation**

An experimental feature representation for facial shape classification.

**129-feature representation**

A representation combining:

- 27 engineered geometric features
- 102 normalized landmark coordinate features

The 129-feature representation was investigated using SVM-based classification and probability calibration.

### 3. Deep Learning

Historical experiments investigated **EfficientNet-B0** for five-class facial shape classification.

These experiments included training and validation procedures, feature-based comparisons, and investigations into dataset quality.

The complete deep-learning training implementation and trained checkpoint are not included in this repository.

---

## 📊 Experimental Results

The following results originate from historical project records and are not independently verified test scores.

| Model | Reported Metric | Historical Result |
|---|---|---|
| 27-feature baseline | Independent test performance | Not established |
| 105-feature candidate | Independently verified performance | Not established |
| 129-feature calibrated candidate | Balanced Accuracy | ≈ 76.8% |
| EfficientNet-B0 | Provisional Validation Accuracy | ≈ 54.21% |

### Interpretation

**129-feature calibrated model**

The reported balanced accuracy of approximately 76.8% originated from an earlier reference evaluation.

It should not be interpreted as independently verified five-class generalization performance.

**EfficientNet-B0**

The historical validation accuracy of approximately 54.21% was obtained using a provisional validation set of 795 images.

The validation process had important limitations, including model selection using validation results and concerns about dataset integrity.

> ⚠️ **Important:** These results come from different experimental settings and should not be directly compared as equivalent independent test results.

For additional context, see [Model Results](docs/MODEL_RESULTS.md).

---

## 🧪 Dataset Integrity and Limitations

Dataset quality and evaluation reliability became central research concerns.

The project investigated:

- Exact duplicate images
- Near-duplicate image detection
- Potential train/validation leakage
- Label consistency
- Facial landmark reliability
- Dataset provenance
- Evaluation split integrity

Historical UCF selfie evaluation resources covered only three of the five intended classes:

- Heart
- Oval
- Round

Consequently, those resources alone could not establish independent five-class classification performance.

### Research Limitations

The following limitations remain:

1. No sufficiently verified independent five-class test evaluation is established.
2. Historical evaluation results are affected by dataset-quality and methodological uncertainties.
3. Trained model artifacts are not distributed in this repository.
4. Some research scripts depend on historical Docker paths and experimental files.
5. Complete end-to-end reproducibility has not been established.

These limitations are documented to support transparent interpretation of the research.

---

## 📁 Repository Structure

```text
face-shape-recognition/
│
├── services/
│   ├── face_shape_ml_predictor.py
│   ├── face_shape_ml_predictor_105_candidate_v3.py
│   ├── face_shape_ml_predictor_129_candidate.py
│   ├── face_shape_ml_predictor_129_calibrated_candidate_v2.py
│   └── face_shape_service_largest_box.py
│
├── research/
│   ├── v25_reconstruct_129.py
│   ├── v30_confirmed_leakage.py
│   ├── v31_leakage_impact.py
│   ├── d20g_clean_manifest.py
│   ├── d20h_near_duplicate_audit.py
│   ├── d20s_model_comparison.py
│   └── d20t_label_quality_review.py
│
├── docs/
│   ├── MODEL_RESULTS.md
│   ├── RESEARCH_STATUS.md
│   ├── REPRODUCIBILITY.md
│   ├── PUBLICATION_CHECKLIST.md
│   └── FILE_MANIFEST_SHA256.txt
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🛠 Dependencies

The historical backend environment reported Python 3.12.14 and the following selected package versions:

| Package | Version |
|---|---|
| NumPy | 2.5.4 |
| Scikit-learn | 1.9.1 |
| SciPy | 1.18.1 |
| Joblib | 1.6.0 |
| Pillow | 13.0.0 |
| OpenCV Contrib Headless | 4.14.0.94 |
| Threadpoolctl | 3.7.0 |
| Narwhals | 2.27.1 |

These versions describe a historical environment snapshot. The supplied `requirements.txt` is not a fully verified, cross-platform dependency lockfile.

Deep-learning dependencies are not fully represented by this environment snapshot.

---

## ⚙️ Execution and Reproducibility

**This repository does not currently provide a verified standalone execution workflow.**

Historical source files contain paths such as:

- `/app/models/`
- `/app/calibration_dataset/`
- `/benchmark/`

Running the code may require additional resources, including:

- Trained `.joblib` models
- OpenCV landmark model files
- Input datasets
- Feature caches
- Historical experiment manifests
- Additional evaluation outputs

Some research scripts execute operations at startup and may write files.

Do not execute these scripts against operational systems or private datasets without reviewing their dependencies and output paths.

All 12 selected Python files successfully passed AST syntax parsing during archive preparation.

However, syntax parsing does not establish successful execution, reproducibility, scientific validity, or security.

See [Reproducibility Documentation](docs/REPRODUCIBILITY.md) for further information.

---

## 📚 Research Documentation

Additional documentation is available:

| Document | Description |
|---|---|
| [Model Results](docs/MODEL_RESULTS.md) | Historical performance metrics and evaluation limitations |
| [Research Status](docs/RESEARCH_STATUS.md) | Research findings, unresolved questions, and current status |
| [Reproducibility](docs/REPRODUCIBILITY.md) | Requirements and limitations for reproducing experiments |
| [Publication Checklist](docs/PUBLICATION_CHECKLIST.md) | Precautions for publishing code and research artifacts |
| [File Manifest](docs/FILE_MANIFEST_SHA256.txt) | SHA-256 checksums of archived source files |

---

## 🔐 Privacy and Research Ethics

This repository does not include facial image datasets, private user photographs, trained model weights, or API credentials.

Facial shape classification is subject to methodological limitations, dataset bias, landmark detection uncertainty, and differences in image capture conditions.

Model predictions should not be interpreted as objective measures of personal appearance or used for consequential decisions without appropriate validation.

External datasets and model assets remain subject to their respective licensing, copyright, and privacy requirements.

Never load untrusted serialized `.joblib` files.

---

## 📄 License

This repository includes an [MIT License](LICENSE).

The repository owner is responsible for verifying the right to distribute all included source files under this license.

The MIT License does not automatically extend to third-party datasets, pretrained model weights, images, or external software assets.

---

**Research Archive — December 2026**

*Salam Beauty | Face Shape Recognition*

*Preserved for research transparency, methodological review, and future reproducibility work. Not intended for production use.*
