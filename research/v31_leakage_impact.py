import csv
import json
from pathlib import Path
from collections import Counter

import cv2
import numpy as np

from services import face_shape_ml_predictor_129_calibrated_candidate_v2 as m129

ROOT = Path("/app")
BENCH = Path("/benchmark")
OUT = BENCH / "v31_results"
OUT.mkdir(parents=True, exist_ok=True)

DATASET = ROOT / "calibration_dataset/FaceShape Dataset/testing_set"
TEST_CSV = ROOT / "face_shape_testing_features_geometry_v4.csv"
TRAIN_CSV = ROOT / "face_shape_training_features_geometry_v5.csv"
REVIEW_CSV = BENCH / "v29b_duplicate_review/v29_pairs.csv"

CONFIRMED_INDICES = [
    0, 1, 2, 3, 4, 5, 6,
    7, 8, 9, 11, 14, 23, 25
]

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def make_key(label, filename):
    return (
        str(label).strip().lower(),
        str(filename).strip().lower()
    )

test_rows = read_csv(TEST_CSV)
train_rows = read_csv(TRAIN_CSV)
review_rows = read_csv(REVIEW_CSV)

if len(review_rows) != 30:
    raise RuntimeError("Unexpected V29b review row count")

train_keys = {
    make_key(r["expected"], r["file"])
    for r in train_rows
}
test_keys = {
    make_key(r["expected"], r["file"])
    for r in test_rows
}

leaked_keys = set()

for i in CONFIRMED_INDICES:
    pair = review_rows[i]
    test_path = Path(pair["test_file"])
    train_path = Path(pair["train_file"])

    tk = make_key(test_path.parent.name, test_path.name)
    tr = make_key(train_path.parent.name, train_path.name)

    if tk not in test_keys or tr not in train_keys:
        raise RuntimeError(f"Leakage pair missing from CSV: {i}")

    leaked_keys.add(tk)

assert len(leaked_keys) == 14

artifact = m129.get_artifact_v2()
model = artifact["calibrated_model"]
classes = [str(x) for x in model.classes_]
base_names = list(artifact["base_feature_names"])

records = []
failures = []
geometry_diffs = []

print("=== V31 CALIBRATED MODEL LEAKAGE IMPACT ===", flush=True)
print("Test CSV rows:", len(test_rows), flush=True)
print("Confirmed leaked test keys:", len(leaked_keys), flush=True)

for index, row in enumerate(test_rows, 1):
    label = row["expected"].strip().lower()
    filename = row["file"]
    key = make_key(label, filename)

    path = DATASET / label.capitalize() / filename

    # Resolve class folder names independent of capitalization.
    if not path.is_file():
        folders = {
            p.name.lower(): p
            for p in DATASET.iterdir()
            if p.is_dir()
        }
        folder = folders.get(label)
        if folder is not None:
            path = folder / filename

    try:
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError("Image unreadable")

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pts = m129.get_landmarks(rgb)

        features = m129.extract_129_features_from_landmarks(pts)
        features = np.asarray(features, dtype=np.float64)

        if features.shape != (129,):
            raise RuntimeError(f"Shape: {features.shape}")

        prob = model.predict_proba(features.reshape(1, -1))[0]
        predicted = classes[int(np.argmax(prob))]

        available_names = [
            name for name in base_names
            if name in row and row[name] not in (None, "")
        ]

        if available_names:
            reference = np.array(
                [float(row[name]) for name in available_names]
            )
            current = np.array(
                [features[base_names.index(name)]
                 for name in available_names]
            )
            feature_max_diff = float(
                np.max(np.abs(reference-current))
            )
            geometry_diffs.append(feature_max_diff)
        else:
            feature_max_diff = None

        result = {
            "file": filename,
            "true": label,
            "predicted": predicted,
            "correct": int(predicted == label),
            "known_duplicate": int(key in leaked_keys),
            "max_geometry_difference": feature_max_diff,
        }

        for name, value in zip(classes, prob):
            result["prob_" + name] = float(value)

        records.append(result)

    except Exception as exc:
        failures.append({
            "file": filename,
            "true": label,
            "error": str(exc)
        })

    if index % 100 == 0 or index == len(test_rows):
        print(
            f"Processed {index}/{len(test_rows)} "
            f"success={len(records)} failures={len(failures)}",
            flush=True
        )

def metrics(items):
    if not items:
        return {"n": 0}

    recalls = {}
    confusion = {}

    for label in classes:
        subset = [r for r in items if r["true"] == label]
        count = len(subset)
        hits = sum(r["correct"] for r in subset)

        recalls[label] = hits / count if count else None
        confusion[label] = {
            predicted: sum(
                r["predicted"] == predicted
                for r in subset
            )
            for predicted in classes
        }

    valid_recalls = [
        value for value in recalls.values()
        if value is not None
    ]

    accuracy = sum(
        r["correct"] for r in items
    ) / len(items)

    return {
        "n": len(items),
        "accuracy": accuracy,
        "balanced_accuracy": (
            float(np.mean(valid_recalls))
            if valid_recalls else None
        ),
        "recall_by_class": recalls,
        "predictions": dict(
            Counter(r["predicted"] for r in items)
        ),
        "confusion": confusion,
    }

all_metrics = metrics(records)
clean_metrics = metrics([
    r for r in records
    if not r["known_duplicate"]
])
duplicate_metrics = metrics([
    r for r in records
    if r["known_duplicate"]
])

report = {
    "model_version": artifact["version"],
    "test_csv_rows": len(test_rows),
    "confirmed_duplicate_keys": len(leaked_keys),
    "successful_records": len(records),
    "failures": failures,
    "all_test": all_metrics,
    "without_confirmed_duplicates": clean_metrics,
    "confirmed_duplicates_only": duplicate_metrics,
    "geometry_max_abs_diff": (
        max(geometry_diffs) if geometry_diffs else None
    ),
    "geometry_median_max_abs_diff": (
        float(np.median(geometry_diffs))
        if geometry_diffs else None
    ),
}

json_path = OUT / "v31_report.json"
json_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

csv_path = OUT / "v31_predictions.csv"

if records:
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

print("\n=== V31 SUMMARY ===")

for title, result in [
    ("ALL", all_metrics),
    ("WITHOUT_DUPLICATES", clean_metrics),
    ("DUPLICATES_ONLY", duplicate_metrics),
]:
    print("\n", title)
    print("N:", result.get("n"))
    print("Accuracy:", result.get("accuracy"))
    print("Balanced Accuracy:", result.get("balanced_accuracy"))
    print("Recall:", result.get("recall_by_class"))
    print("Predictions:", result.get("predictions"))
    print("Confusion:", result.get("confusion"))

print("\nFAILED:", len(failures))
print("GEOMETRY MAX DIFFERENCE:",
      report["geometry_max_abs_diff"])
print("GEOMETRY MEDIAN MAX DIFFERENCE:",
      report["geometry_median_max_abs_diff"])
print("REFERENCE TEST BA (metadata):",
      artifact.get("reference_metrics", {}).get(
          "calibrated_test_ba"
      ))
print("REPORT:", json_path)
print("PREDICTIONS:", csv_path)
print("=== V31 COMPLETE ===")
