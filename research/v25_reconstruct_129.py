import numpy as np
from collections import Counter

import services.face_shape_ml_predictor_129_calibrated_candidate_v2 as m129

PATH = "/app/face_shape_landmark_representation_v1.npz"

print("\n=== V25 RECONSTRUCT 129 FEATURES ===")

with np.load(PATH, allow_pickle=False) as data:
    X27 = data["X27"].copy()
    X68 = data["X68"].copy()
    y = data["y"].astype(str)

n = len(y)
pts = X68.reshape(n, 68, 2)

artifact = m129.get_artifact_v2()
base_names = list(artifact["base_feature_names"])

print("Samples:", n)
print("X27 shape:", X27.shape)
print("X68 shape:", X68.shape)

print("\n=== CHECK GEOMETRY RECONSTRUCTION ===")

sample_indices = np.linspace(
    0, n - 1, min(50, n), dtype=int
)

diffs = []
failures = []

for i in sample_indices:
    try:
        features = m129.extract_27_features_from_landmarks(
            pts[i]
        )

        computed = np.asarray(
            [features[name] for name in base_names],
            dtype=float
        )

        diffs.append(
            np.abs(computed - X27[i])
        )

    except Exception as exc:
        failures.append((int(i), str(exc)))

if diffs:
    D = np.vstack(diffs)

    print("Checked samples:", len(diffs))
    print("Maximum difference:", float(D.max()))
    print("Median difference:", float(np.median(D)))
    print(
        "Values differing by > 1e-6:",
        int((D > 1e-6).sum())
    )

print("Reconstruction failures:", failures[:10])

print("\n=== RECONSTRUCT INTERNAL FEATURES ===")

X102 = np.empty((n, 102), dtype=np.float64)

for i in range(n):
    X102[i] = m129.internal_local_from_landmarks(
        pts[i]
    )

X129 = np.concatenate([X27, X102], axis=1)

print("X102 shape:", X102.shape)
print("X129 shape:", X129.shape)
print("All finite:", bool(np.isfinite(X129).all()))

assert X129.shape == (3977, 129)
assert np.isfinite(X129).all()

print("\n=== CALIBRATED MODEL PREDICTIONS ===")

model = artifact["calibrated_model"]
classes = [str(x) for x in model.classes_]

print("Model classes:", classes)

proba = model.predict_proba(X129)

assert proba.shape == (n, len(classes))
assert np.isfinite(proba).all()

predictions = np.asarray(classes)[
    np.argmax(proba, axis=1)
]

print("\nPREDICTION DISTRIBUTION")

counts = Counter(predictions.tolist())

for label in classes:
    count = counts[label]

    print(
        label,
        count,
        f"{100 * count / n:.2f}%"
    )

print("\n=== TRUE LABEL VS PREDICTION ===")

print(
    "true_label".ljust(12),
    *[name.rjust(9) for name in classes]
)

for true_label in classes:
    mask = y == true_label
    row = Counter(predictions[mask].tolist())

    print(
        true_label.ljust(12),
        *[str(row[name]).rjust(9) for name in classes]
    )

print("\n=== PROBABILITY SUMMARY ===")

for label in classes:
    mask = y == label

    if not mask.any():
        continue

    selected = proba[mask]
    mean_prob = selected.mean(axis=0)

    print(
        label,
        "n=", int(mask.sum()),
        "mean_probability=",
        {
            cls: round(float(p), 4)
            for cls, p in zip(classes, mean_prob)
        }
    )

print("\nIMPORTANT:")
print("These are predictions on training records.")
print("They are NOT independent test-set accuracy.")

print("\n=== V25 COMPLETE ===")
