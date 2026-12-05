from pathlib import Path
from collections import Counter
import csv
import json

BASE = Path("/benchmark/d20_deep_learning")
SOURCE = BASE / "d20e_dataset_audit"
OUT = BASE / "d20g_clean_manifest"
OUT.mkdir(parents=True, exist_ok=True)

def load(name):
    path = SOURCE / name
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

manifest = load("image_manifest.csv")
exact = load("exact_duplicate_pairs.csv")
cross = load("cross_split_dhash_candidates.csv")

if len(manifest) != 5000 or len(exact) != 4 or len(cross) != 8:
    raise RuntimeError("Unexpected audit input counts")

# Four SHA-confirmed duplicates: retain the A copy.
remove_exact = {r["path_b"] for r in exact}

# All eight cross-split pairs were visually confirmed.
# Keep Niten Test untouched; exclude the training-side copies.
remove_cross = {r["train_path"] for r in cross}

remove_bad = {
    r["path"] for r in manifest
    if r["split"] == "training_set"
    and r["status"] != "ok"
}

if (len(remove_exact), len(remove_cross), len(remove_bad)) != (4, 8, 2):
    raise RuntimeError("Unexpected exclusion counts")

excluded = remove_exact | remove_cross | remove_bad

if len(excluded) != 14:
    raise RuntimeError("Exclusion sets overlap unexpectedly")

train = [
    r for r in manifest
    if r["split"] == "training_set"
]

train_paths = {r["path"] for r in train}
if not excluded.issubset(train_paths):
    raise RuntimeError("Exclusion path missing from training manifest")

clean = [
    {
        "path": r["path"],
        "label": r["class"],
        "sha256": r["sha256"],
        "dhash": r["dhash"],
        "width": r["width"],
        "height": r["height"]
    }
    for r in train
    if r["path"] not in excluded
]

if len(clean) != 3986:
    raise RuntimeError(f"Expected 3986, got {len(clean)}")

if len({r["path"] for r in clean}) != len(clean):
    raise RuntimeError("Duplicate paths")

if len({r["sha256"] for r in clean}) != len(clean):
    raise RuntimeError("Remaining exact SHA duplicate")

def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

write_csv(
    OUT / "clean_training_manifest.csv",
    clean,
    ["path", "label", "sha256", "dhash", "width", "height"]
)

exclusion_rows = []
for path in sorted(excluded):
    if path in remove_bad:
        reason = "unreadable"
    elif path in remove_exact:
        reason = "exact_training_duplicate"
    else:
        reason = "confirmed_cross_split_duplicate"

    exclusion_rows.append({
        "path": path,
        "reason": reason
    })

write_csv(
    OUT / "excluded_records.csv",
    exclusion_rows,
    ["path", "reason"]
)

distribution = dict(sorted(Counter(
    r["label"] for r in clean
).items()))

summary = {
    "original_training_files": 4000,
    "excluded_unreadable": 2,
    "excluded_exact_duplicates": 4,
    "excluded_cross_split_duplicates": 8,
    "clean_training_files": len(clean),
    "distribution": distribution,
    "identity_independence_verified": False,
    "near_duplicate_audit_complete": False,
    "training_started": False
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("=== D20-G CLEAN MANIFEST ===")
print("ORIGINAL TRAIN:", 4000)
print("EXCLUDED:", len(excluded))
print("CLEAN TRAIN:", len(clean))
print("CLASS DISTRIBUTION:", distribution)
print("OUTPUT:", OUT)
print("TRAIN/VALIDATION SPLIT CREATED: NO")
print("SOURCE IMAGES MODIFIED: NO")
print("PRODUCTION MODIFIED: NO")
print("UCF LOCKED TEST ACCESSED: NO")
print("=== D20-G COMPLETE ===")
