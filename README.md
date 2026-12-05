<div align="center">

# 🧠 Face Shape Recognition — Salam Beauty

### *Research Archive — Five-Class Facial Shape Classification*

[![Status](https://img.shields.io/badge/Status-Research%20Archive-orange?style=for-the-badge)]()
[![Date](https://img.shields.io/badge/Archive%20Date-December%202026-blue?style=for-the-badge)]()
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)]()
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)]()
[![Validation](https://img.shields.io/badge/AST%20Parsed-12%20files-success?style=for-the-badge)]()

</div>

---

> ⚠️ **Important Notice**
> This repository is a **research archive** (December 2026). It is **not production-validated** and **cannot be independently reproduced** from this repository alone. No trained models, datasets, or runnable demo are included.

---

## 📑 Table of Contents

- [Overview](#-overview)
- [What is Included](#-what-is-included)
- [Evidence & Limitations](#-evidence--limitations)
- [Run Status](#-run-status)
- [Validation Performed](#-validation-performed)
- [Data, Models & Third-Party Assets](#-data-models--third-party-assets)
- [License](#-license)

---

## 🔍 Overview

This repository preserves selected, **original Python source files** from the **Salam Beauty** five-class facial-shape classification research project. It covers:

- 📐 Facial landmarks extraction
- 🧬 Handcrafted feature engineering
- 🤖 Candidate classifier evaluation
- 🗂️ Dataset integrity checks
- 📊 Historical evaluation scripts

**Target Classes:**
> ❤️ **Heart** · 🥒 **Oblong** · 🥚 **Oval** · 🔵 **Round** · 🟧 **Square**

---

## 📦 What is Included

| Path | Description |
|------|-------------|
| `services/` | Historical **27-**, **105-**, and **129-feature** prediction code, plus a **Haar/LBF** facial-landmark service. |
| `research/` | Seven historical scripts for feature reconstruction, duplicate/leakage investigations, training-manifest cleaning, train-only model comparison, and label-quality review. |
| `requirements.txt` | Snapshot of selected package versions reported from the historical backend Docker environment. **Not a fully validated environment lockfile.** |
| `docs/` | Study status, reproducibility requirements, and publication precautions. |

> 📝 **Note on Provenance**
> Source files were copied **without algorithmic changes**, so hardcoded `/app/...` and `/benchmark/...` paths have been preserved for provenance. They are **not out-of-the-box portable** scripts.

---

## ⚠️ Evidence & Limitations

Historical project handover notes report the following figures — **none of which are independently verified test results**:

| Metric | Reported Value | Caveats |
|--------|----------------|---------|
| **129-feature balanced accuracy** | ≈ `0.768` | Calibrated on an original reference split. **Not a verified independent five-class test result.** |
| **EfficientNet-B0 validation accuracy** | ≈ `0.5421` | Evaluated on **795 validation images**, with selection and data-integrity limitations. |

> 🚫 **Do not compare these numbers** as if they came from equivalent independent test sets.

Additional limitations:
- The **UCF selfie resource** used in historical work covered only **3 of the 5** desired classes.
- **Duplicate/near-duplicate leakage** and **label consistency** were investigated; five-class generalization remains **unverified**.
- The **EfficientNet training implementation** and **model weights** are **not included** in this archive.

📄 See [`RESEARCH_STATUS.md`](./docs/RESEARCH_STATUS.md) for full details.

---

## 🛑 Run Status

**No one-command demo is provided.** The supplied archive is missing:

- ❌ Trained `.joblib` artifacts
- ❌ OpenCV Haar/LBF model resources
- ❌ Input datasets, manifests, and feature caches
- ❌ Full application environment

> ⚡ **Warning:** Some research scripts execute at import/startup and may write outputs. **Do not run them** without reviewing their required inputs and output paths.

📄 For reproducibility requirements, see [`REPRODUCIBILITY.md`](./docs/REPRODUCIBILITY.md).
📄 For safe-publication guidance, see [`PUBLICATION_CHECKLIST.md`](./docs/PUBLICATION_CHECKLIST.md).

---

## ✅ Validation Performed

The following lightweight checks were performed on this archive:

| Check | Result |
|-------|--------|
| AST syntax parsing | ✅ All **12** supplied Python files passed |
| Credential pattern scan | ✅ No obvious credential strings detected |

> 🔐 **Disclaimer**
> AST parsing does **not** demonstrate runtime success, scientific validity, independence of data splits, or security. Manual review and repository secret scanning are **still required**.

---

## 🗃️ Data, Models & Third-Party Assets

The following are **explicitly not included** in this repository:

- 🖼️ Facial images or datasets
- 🧠 Model weights
- 🔑 API keys
- 📦 Proprietary OpenCV landmark/cascade assets

> 📜 Obtain any required external artifacts from their **legitimate distributors only**, after reviewing their **licensing and privacy terms**.
>
> 🛡️ **Never unpickle untrusted `.joblib` files.**

---

## 📄 License

This repository currently includes an **MIT [`LICENSE`](./LICENSE)** file.

> ⚖️ The repository owner must:
> - Confirm authority to license all published source code under those terms.
> - Review third-party components and contributor rights **separately**.
> - Note that the MIT license **does not automatically grant rights** to external datasets, images, or model artifacts.

---

<div align="center">

<sub>📁 *Research Archive — Preserved for provenance, not for production use.*</sub>

</div>
