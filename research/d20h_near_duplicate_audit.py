from pathlib import Path
from collections import Counter, defaultdict
import csv
import json

BASE = Path("/benchmark/d20_deep_learning")
SOURCE = BASE / "d20g_clean_manifest"
OUT = BASE / "d20h_near_duplicate_audit"
OUT.mkdir(parents=True, exist_ok=True)

THRESHOLD = 4
MAX_SAVED_PAIRS = 2000

manifest_path = SOURCE / "clean_training_manifest.csv"

with manifest_path.open(
    encoding="utf-8-sig", newline=""
) as f:
    rows = list(csv.DictReader(f))

print("=== D20-H INTERNAL NEAR-DUPLICATE AUDIT ===", flush=True)

if len(rows) != 3986:
    raise RuntimeError(
        f"Expected 3986 records; found {len(rows)}"
    )

if len({r["path"] for r in rows}) != len(rows):
    raise RuntimeError("Duplicate paths in clean manifest")

if any(not r["dhash"] for r in rows):
    raise RuntimeError("Missing dHash in clean manifest")

hashes = [int(r["dhash"], 16) for r in rows]
labels = [r["label"] for r in rows]

n = len(rows)
total_comparisons = n * (n - 1) // 2

# Candidate links are provisional; not verified identity groups.
parent = list(range(n))
size = [1] * n

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    ra, rb = find(a), find(b)
    if ra == rb:
        return
    if size[ra] < size[rb]:
        ra, rb = rb, ra
    parent[rb] = ra
    size[ra] += size[rb]

total_candidates = 0
cross_class_candidates = 0
distance_counts = Counter()
class_pair_counts = Counter()
degree = [0] * n
saved_pairs = []

for i in range(n):
    hi = hashes[i]

    for j in range(i + 1, n):
        distance = (hi ^ hashes[j]).bit_count()

        if distance > THRESHOLD:
            continue

        total_candidates += 1
        distance_counts[distance] += 1
        degree[i] += 1
        degree[j] += 1

        pair_classes = tuple(sorted(
            (labels[i], labels[j])
        ))
        class_pair_counts[pair_classes] += 1

        if labels[i] != labels[j]:
            cross_class_candidates += 1

        union(i, j)

        if len(saved_pairs) < MAX_SAVED_PAIRS:
            saved_pairs.append({
                "path_a": rows[i]["path"],
                "path_b": rows[j]["path"],
                "class_a": labels[i],
                "class_b": labels[j],
                "dhash_distance": distance,
                "same_class": labels[i] == labels[j]
            })

    if (i + 1) % 500 == 0:
        print(
            f"Compared {i+1}/{n} images",
            flush=True
        )

groups = defaultdict(list)

for i in range(n):
    groups[find(i)].append(i)

multi_groups = [
    members for members in groups.values()
    if len(members) > 1
]

multi_groups.sort(
    key=lambda g: (-len(g), min(g))
)

group_records = []

for group_id, members in enumerate(multi_groups, 1):
    classes = sorted({
        labels[i] for i in members
    })

    for i in members:
        group_records.append({
            "group_id": group_id,
            "group_size": len(members),
            "path": rows[i]["path"],
            "label": labels[i],
            "class_conflict": len(classes) > 1,
            "degree": degree[i]
        })

def save_csv(path, data, fields):
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(data)

# Prefer closest candidates in the review file.
saved_pairs.sort(
    key=lambda x: (
        x["dhash_distance"],
        x["class_a"] == x["class_b"],
        x["path_a"],
        x["path_b"]
    )
)

save_csv(
    OUT / "candidate_pairs.csv",
    saved_pairs,
    [
        "path_a", "path_b",
        "class_a", "class_b",
        "dhash_distance", "same_class"
    ]
)

save_csv(
    OUT / "candidate_groups.csv",
    group_records,
    [
        "group_id", "group_size",
        "path", "label",
        "class_conflict", "degree"
    ]
)

summary = {
    "manifest_images": n,
    "pairwise_comparisons": total_comparisons,
    "dhash_threshold": THRESHOLD,
    "total_candidate_pairs": total_candidates,
    "saved_candidate_pairs": len(saved_pairs),
    "candidate_file_truncated": total_candidates > len(saved_pairs),
    "cross_class_candidate_pairs": cross_class_candidates,
    "distance_distribution": dict(
        sorted(distance_counts.items())
    ),
    "candidate_connected_groups": len(multi_groups),
    "images_in_candidate_groups": sum(
        len(g) for g in multi_groups
    ),
    "largest_candidate_group": max(
        (len(g) for g in multi_groups),
        default=0
    ),
    "class_pair_distribution": {
        "|".join(k): v
        for k, v in sorted(class_pair_counts.items())
    },
    "groups_are_visually_verified": False,
    "train_validation_split_created": False,
    "source_images_modified": False,
    "production_modified": False,
    "ucf_locked_test_accessed": False
}

(OUT / "summary.json").write_text(
    json.dumps(
        summary, indent=2, ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n=== D20-H RESULTS ===")
print("IMAGES:", n)
print("COMPARISONS:", total_comparisons)
print("DHASH THRESHOLD:", THRESHOLD)
print("CANDIDATE PAIRS:", total_candidates)
print("CROSS-CLASS PAIRS:", cross_class_candidates)
print("DISTANCE DISTRIBUTION:",
      dict(sorted(distance_counts.items())))
print("CONNECTED GROUPS:", len(multi_groups))
print("IMAGES IN GROUPS:",
      sum(len(g) for g in multi_groups))
print("LARGEST GROUP:",
      summary["largest_candidate_group"])
print("CANDIDATE PAIRS SAVED:",
      len(saved_pairs))
print("REVIEW FILE TRUNCATED:",
      summary["candidate_file_truncated"])
print("OUTPUT:", OUT)
print("VISUAL CONFIRMATION REQUIRED: YES")
print("TRAIN/VALIDATION SPLIT CREATED: NO")
print("SOURCE IMAGES MODIFIED: NO")
print("PRODUCTION MODIFIED: NO")
print("UCF LOCKED TEST ACCESSED: NO")
print("=== D20-H COMPLETE ===")
