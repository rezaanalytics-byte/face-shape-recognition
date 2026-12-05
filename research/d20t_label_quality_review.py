from pathlib import Path
import csv, json, hashlib
import numpy as np
from PIL import Image, ImageOps, ImageDraw
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

BASE = Path("/benchmark/d20_deep_learning")
CACHE = BASE / "d20p_full_feature_cache"
SPLIT = BASE / "d20j_provisional_split"
OUT = BASE / "d20t_label_quality_review"
ROOT = Path(
    "/app/calibration_dataset/FaceShape Dataset/training_set"
).resolve()

OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["Heart", "Oblong", "Oval", "Round", "Square"]
SEED = 20261113

print("=== D20-T TRAIN-ONLY ERROR REVIEW ===", flush=True)

manifest_path = SPLIT / "train_manifest.csv"

with manifest_path.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 3177

config = json.loads(
    (CACHE / "config.json").read_text(encoding="utf-8")
)

sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
assert config["train_manifest_sha256"] == sha
assert config["feature_dim"] == 1280
assert config["classes"] == CLASSES

xs, ys = [], []

for k in range(32):
    subset = rows[k*100:(k+1)*100]
    chunk = CACHE / "train" / f"chunk_{k:04d}.npz"

    with np.load(chunk, allow_pickle=False) as z:
        x = z["features"].copy()
        y = z["labels"].copy()
        paths = z["paths"].tolist()

    expected_labels = np.array(
        [CLASSES.index(r["label"]) for r in subset]
    )

    assert x.shape == (len(subset), 1280)
    assert np.array_equal(y, expected_labels)
    assert paths == [r["path"] for r in subset]
    assert np.isfinite(x).all()

    xs.append(x)
    ys.append(y)

X = np.concatenate(xs)
y = np.concatenate(ys)

proba = np.full((len(y), 5), np.nan, dtype=np.float64)
fold_id = np.zeros(len(y), dtype=np.int64)

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=SEED
)

for fold, (fit_idx, hold_idx) in enumerate(cv.split(X, y), 1):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=0.001,
            solver="lbfgs",
            max_iter=1500,
            random_state=SEED
        ))
    ])

    model.fit(X[fit_idx], y[fit_idx])
    probs = model.predict_proba(X[hold_idx])

    assert np.array_equal(
        model.named_steps["classifier"].classes_,
        np.arange(5)
    )

    proba[hold_idx] = probs
    fold_id[hold_idx] = fold

    print(f"OOF FOLD {fold}/3: COMPLETE", flush=True)

assert np.isfinite(proba).all()
assert np.all(fold_id > 0)

pred = proba.argmax(axis=1)
confidence = proba.max(axis=1)
top2 = np.sort(proba, axis=1)[:, -2:]
margin = top2[:, 1] - top2[:, 0]
correct = pred == y

# Highest-confidence incorrect predictions:
wrong = np.flatnonzero(~correct)
wrong = sorted(
    wrong,
    key=lambda i: (-confidence[i], i)
)[:16]

# Correct but ambiguous predictions, useful as controls:
uncertain = np.flatnonzero(correct)
uncertain = sorted(
    uncertain,
    key=lambda i: (margin[i], i)
)[:8]

selected = (
    [("HIGH_CONFIDENCE_ERROR", i) for i in wrong]
    + [("LOW_MARGIN_CORRECT", i) for i in uncertain]
)

registry = []
tile_w, tile_h = 320, 360

for number, (category, i) in enumerate(selected, 1):
    path = Path(rows[i]["path"]).resolve()

    if not path.is_relative_to(ROOT):
        raise RuntimeError(f"Unexpected path: {path}")

    registry.append({
        "review_id": f"T{number:02d}",
        "category": category,
        "path": str(path),
        "dataset_label": CLASSES[int(y[i])],
        "oof_prediction": CLASSES[int(pred[i])],
        "oof_confidence": round(float(confidence[i]), 6),
        "top2_margin": round(float(margin[i]), 6),
        "fold": int(fold_id[i]),
        "review_verdict": "pending",
        "notes": ""
    })

tiles = []

for item in registry:
    tile = Image.new("RGB", (tile_w, tile_h), "white")
    draw = ImageDraw.Draw(tile)

    with Image.open(item["path"]) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
        image.thumbnail((300, 278))

    x0 = (tile_w-image.width)//2
    y0 = 4 + (278-image.height)//2
    tile.paste(image, (x0, y0))

    draw.text(
        (7, 287),
        f"{item['review_id']} | {item['category']}",
        fill="black"
    )
    draw.text(
        (7, 306),
        f"Label: {item['dataset_label']}",
        fill="black"
    )
    draw.text(
        (7, 325),
        f"OOF: {item['oof_prediction']} "
        f"| p={item['oof_confidence']:.3f}",
        fill="black"
    )
    draw.text(
        (7, 343),
        f"Margin: {item['top2_margin']:.3f}",
        fill="black"
    )

    tiles.append(tile)

columns = 4
rows_per_page = 3

for start in range(0, len(tiles), columns * rows_per_page):
    subset = tiles[start:start+columns*rows_per_page]
    rows_needed = (len(subset)+columns-1)//columns
    sheet = Image.new(
        "RGB",
        (columns*tile_w, rows_needed*tile_h),
        "#dddddd"
    )

    for j, tile in enumerate(subset):
        sheet.paste(
            tile,
            ((j % columns)*tile_w, (j // columns)*tile_h)
        )

    page = start // (columns*rows_per_page) + 1
    path = OUT / f"review_sheet_{page:02d}.jpg"
    sheet.save(path, quality=92)
    print("SHEET:", path, flush=True)

with (OUT / "review_registry.csv").open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=list(registry[0]))
    writer.writeheader()
    writer.writerows(registry)

summary = {
    "stage": "D20-T",
    "samples": len(y),
    "oof_errors": int((~correct).sum()),
    "oof_accuracy": float(correct.mean()),
    "selected_high_confidence_errors": len(wrong),
    "selected_low_margin_correct": len(uncertain),
    "selection_is_biased_for_review": True,
    "labels_verified": False,
    "identity_disjointness_verified": False,
    "validation_accessed": False,
    "production_modified": False,
    "ucf_locked_test_accessed": False
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n=== D20-T RESULTS ===")
print("TRAIN SAMPLES:", len(y))
print("OOF ACCURACY:", round(float(correct.mean()), 6))
print("OOF ERRORS:", int((~correct).sum()))
print("HIGH CONFIDENCE ERRORS SELECTED:", len(wrong))
print("LOW MARGIN CONTROLS SELECTED:", len(uncertain))
print("REVIEW SHEETS:", 2)
print("LABEL ERRORS CONFIRMED: NO")
print("VALIDATION ACCESSED: NO")
print("PRODUCTION MODIFIED: NO")
print("UCF LOCKED TEST ACCESSED: NO")
print("=== D20-T COMPLETE ===")
