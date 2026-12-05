import csv
from pathlib import Path
from collections import Counter

ROOT = Path("/app")

TRAIN = ROOT / "face_shape_training_features_geometry_v5.csv"
TEST = ROOT / "face_shape_testing_features_geometry_v4.csv"

# Confirmed visually identical photographs.
confirmed = [
    ("oblong", "oblong (322).jpg", "oblong (283).jpg"),
    ("oblong", "oblong (706).jpg", "oblong (718).jpg"),
    ("oval", "oval (675).jpg", "oval (669).jpg"),
    ("oval", "oval (690).jpg", "oval (749).jpg"),
    ("round", "round (996).jpg", "round (218).jpg"),
    ("square", "square (629).jpg", "square (650).jpg"),
    ("square", "square (685).jpg", "square (263).jpg"),
    ("oblong", "oblong (144).jpg", "oblong (153).jpg"),
    ("oval", "oval (698).jpg", "oval (751).jpg"),
    ("round", "round (600).jpg", "round (650).jpg"),
    ("round", "round (984).jpg", "round (34).jpg"),
    ("round", "round (429).jpg", "round (537).jpg"),
    ("round", "round (425).jpg", "round (716).jpg"),
    ("round", "round (944).jpg", "round (35).jpg"),
]

# Correction: verify the confirmed pairs directly
# against the reviewed V29b CSV in benchmark.
review_csv = Path("/benchmark/v29b_duplicate_review/v29_pairs.csv")

# Indices refer to the sorted 30-pair V29b report.
confirmed_indices = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    11, 14, 23, 25
]

def load_keys(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {
            (
                row["expected"].strip().lower(),
                row["file"].strip().lower()
            )
            for row in csv.DictReader(f)
        }

train_keys = load_keys(TRAIN)
test_keys = load_keys(TEST)

print("\n=== V30 CONFIRMED LEAKAGE AUDIT ===")
print("TRAIN FEATURE ROWS:", len(train_keys))
print("TEST FEATURE ROWS:", len(test_keys))

if not review_csv.is_file():
    raise FileNotFoundError(review_csv)

with review_csv.open(encoding="utf-8-sig", newline="") as f:
    records = list(csv.DictReader(f))

if len(records) != 30:
    raise RuntimeError(
        f"Expected 30 V29b pairs, found {len(records)}"
    )

counts = Counter()
included_test_keys = set()

for index in confirmed_indices:
    row = records[index]

    test_path = Path(row["test_file"])
    train_path = Path(row["train_file"])

    test_key = (
        test_path.parent.name.lower(),
        test_path.name.lower()
    )
    train_key = (
        train_path.parent.name.lower(),
        train_path.name.lower()
    )

    test_found = test_key in test_keys
    train_found = train_key in train_keys
    both = test_found and train_found

    counts["reviewed_pairs"] += 1
    counts["both_in_features"] += int(both)
    counts["test_in_features"] += int(test_found)
    counts["train_in_features"] += int(train_found)

    if both:
        included_test_keys.add(test_key)
        counts[f"class_{test_key[0]}"] += 1

    print(
        f"{index:02d}",
        "TEST=", test_path.name,
        "TRAIN=", train_path.name,
        "BOTH_INCLUDED=", both
    )

print("\n=== SUMMARY ===")
print("Confirmed visual pairs:", counts["reviewed_pairs"])
print("Pairs represented in BOTH CSVs:",
      counts["both_in_features"])
print("Unique leaked test rows:",
      len(included_test_keys))

print("Leakage by class:")
for label in ["heart", "oblong", "oval", "round", "square"]:
    print(label, counts[f"class_{label}"])

print(
    "Known leakage share of processed test:",
    f"{100 * len(included_test_keys) / len(test_keys):.3f}%"
)

print("\nIMPORTANT:")
print("This is a lower bound for visually confirmed duplicates.")
print("It does not measure all possible identity leakage.")
print("No dataset rows were removed or changed.")

print("\n=== V30 COMPLETE ===")
