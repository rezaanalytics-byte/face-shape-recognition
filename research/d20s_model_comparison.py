from pathlib import Path
import csv
import json
import hashlib
import time
import warnings
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.exceptions import ConvergenceWarning

BASE = Path("/benchmark/d20_deep_learning")
CACHE = BASE / "d20p_full_feature_cache"
SPLIT = BASE / "d20j_provisional_split"
OUT = BASE / "d20s_reduced_dimension_cv"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["Heart", "Oblong", "Oval", "Round", "Square"]
SEED = 20261113

print("=== D20-S TRAIN-ONLY MODEL COMPARISON ===", flush=True)

manifest_path = SPLIT / "train_manifest.csv"

with manifest_path.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

if len(rows) != 3177:
    raise RuntimeError("Unexpected training count")

config = json.loads(
    (CACHE / "config.json").read_text(encoding="utf-8")
)

manifest_sha = hashlib.sha256(
    manifest_path.read_bytes()
).hexdigest()

assert config["train_manifest_sha256"] == manifest_sha
assert config["classes"] == CLASSES
assert config["feature_dim"] == 1280
assert config["chunk_size"] == 100

xs, ys = [], []

for k in range(32):
    subset = rows[k * 100:(k + 1) * 100]
    path = CACHE / "train" / f"chunk_{k:04d}.npz"

    with np.load(path, allow_pickle=False) as z:
        x = z["features"].copy()
        y = z["labels"].copy()
        paths = z["paths"].tolist()

    expected_y = np.array(
        [CLASSES.index(r["label"]) for r in subset],
        dtype=np.int64
    )

    if x.shape != (len(subset), 1280):
        raise RuntimeError(f"Bad feature shape: {path}")

    if not np.array_equal(y, expected_y):
        raise RuntimeError(f"Bad labels: {path}")

    if paths != [r["path"] for r in subset]:
        raise RuntimeError(f"Bad paths: {path}")

    if not np.isfinite(x).all():
        raise RuntimeError(f"Nonfinite features: {path}")

    xs.append(x)
    ys.append(y)

X = np.concatenate(xs).astype(np.float32)
y = np.concatenate(ys).astype(np.int64)

assert X.shape == (3177, 1280)
assert y.shape == (3177,)

print("TRAIN FEATURES:", X.shape)
print("VALIDATION LOADED: NO")

def logistic(c):
    return LogisticRegression(
        C=c,
        solver="lbfgs",
        max_iter=1500,
        random_state=SEED
    )

def build_model(name):
    if name == "logreg_C_0001":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", logistic(0.001))
        ])

    if name == "pca64_logreg_C_0001":
        return Pipeline([
            ("scale", StandardScaler()),
            ("pca", PCA(
                n_components=64,
                svd_solver="randomized",
                random_state=SEED
            )),
            ("clf", logistic(0.001))
        ])

    if name == "pca64_logreg_C_001":
        return Pipeline([
            ("scale", StandardScaler()),
            ("pca", PCA(
                n_components=64,
                svd_solver="randomized",
                random_state=SEED
            )),
            ("clf", logistic(0.01))
        ])

    if name == "pca128_logreg_C_001":
        return Pipeline([
            ("scale", StandardScaler()),
            ("pca", PCA(
                n_components=128,
                svd_solver="randomized",
                random_state=SEED
            )),
            ("clf", logistic(0.01))
        ])

    if name == "ridge_alpha100":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", RidgeClassifier(alpha=100.0))
        ])

    if name == "ridge_alpha1000":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", RidgeClassifier(alpha=1000.0))
        ])

    raise ValueError(f"Unknown model: {name}")

MODELS = [
    "logreg_C_0001",
    "pca64_logreg_C_0001",
    "pca64_logreg_C_001",
    "pca128_logreg_C_001",
    "ridge_alpha100",
    "ridge_alpha1000"
]

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=SEED
)

# All models use the same folds.
folds = list(cv.split(X, y))
results = []

for name in MODELS:
    train_scores = []
    holdout_scores = []
    warning_count = 0

    print("\nMODEL:", name, flush=True)

    for fold, (fit_idx, hold_idx) in enumerate(folds, 1):
        model = build_model(name)
        start = time.perf_counter()

        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X[fit_idx], y[fit_idx])

        warning_count += sum(
            issubclass(w.category, ConvergenceWarning)
            for w in seen
        )

        train_ba = balanced_accuracy_score(
            y[fit_idx],
            model.predict(X[fit_idx])
        )

        cv_ba = balanced_accuracy_score(
            y[hold_idx],
            model.predict(X[hold_idx])
        )

        train_scores.append(float(train_ba))
        holdout_scores.append(float(cv_ba))

        print(
            f"FOLD={fold}/3 "
            f"TRAIN_BA={train_ba:.5f} "
            f"CV_BA={cv_ba:.5f} "
            f"SECONDS={time.perf_counter()-start:.2f}",
            flush=True
        )

    result = {
        "model": name,
        "train_ba": float(np.mean(train_scores)),
        "cv_ba": float(np.mean(holdout_scores)),
        "cv_std": float(np.std(holdout_scores)),
        "gap": float(np.mean(train_scores) - np.mean(holdout_scores)),
        "warnings": warning_count,
        "fold_cv_scores": json.dumps(holdout_scores)
    }

    results.append(result)

ranked = sorted(
    results,
    key=lambda r: (-r["cv_ba"], r["model"])
)

with (OUT / "model_comparison.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )
    writer.writeheader()
    writer.writerows(ranked)

summary = {
    "stage": "D20-S",
    "data": "train_only",
    "models": ranked,
    "best_train_cv_model": ranked[0]["model"],
    "best_train_cv_ba": ranked[0]["cv_ba"],
    "identity_independence_verified": False,
    "validation_loaded": False,
    "model_saved": False,
    "production_modified": False,
    "ucf_locked_test_accessed": False
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n=== D20-S RESULTS ===")

for r in ranked:
    print(
        f"{r['model']} | "
        f"TRAIN_BA={r['train_ba']:.5f} | "
        f"CV_BA={r['cv_ba']:.5f} | "
        f"GAP={r['gap']:.5f} | "
        f"WARNINGS={r['warnings']}"
    )

print("BEST MODEL:", ranked[0]["model"])
print("BEST TRAIN-ONLY CV BA:",
      round(ranked[0]["cv_ba"], 6))
print("VALIDATION LOADED: NO")
print("MODEL SAVED: NO")
print("PRODUCTION MODIFIED: NO")
print("UCF LOCKED TEST ACCESSED: NO")
print("=== D20-S COMPLETE ===")
