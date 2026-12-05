from pathlib import Path
import math, joblib, numpy as np
from PIL import Image
from io import BytesIO

from services.face_shape_ml_predictor import (
    get_landmarks,
    extract_27_features_from_landmarks,
    features_to_vector,
)

ARTIFACT_PATH = Path(
    "/app/models/face_shape_ml/face_shape_105_region_calibrated_candidate_v3.joblib"
)

_ART = None

def get_artifact_v3():
    global _ART
    if _ART is None:
        _ART = joblib.load(ARTIFACT_PATH)
    return _ART

def extract_105_features_from_landmarks(pts):
    p = np.asarray(pts, dtype=float)

    f = extract_27_features_from_landmarks(p)
    x27 = np.asarray(features_to_vector(f), dtype=float).reshape(-1)

    le = p[36:42].mean(0)
    re = p[42:48].mean(0)
    mid = (le + re) / 2.0

    a = -math.atan2((re-le)[1], (re-le)[0])

    R = np.array([
        [math.cos(a), -math.sin(a)],
        [math.sin(a),  math.cos(a)]
    ])

    q = (p-mid) @ R.T
    q = q[17:68]
    q -= q.mean(0)
    q /= np.sqrt(np.mean(np.sum(q*q, axis=1)))

    brows = q[0:10].reshape(-1)
    nose = q[10:19].reshape(-1)
    mouth = q[31:51].reshape(-1)

    x = np.r_[x27, brows, nose, mouth]

    if x.shape != (105,):
        raise RuntimeError(f"Expected 105 features, got {x.shape}")

    return x

def confidence_band(c):
    if c < 0.50:
        return "low", True
    if c < 0.69:
        return "medium", True
    return "high", False

def predict_face_shape_v3_from_rgb(rgb):
    pts = np.asarray(get_landmarks(rgb), dtype=float)
    x = extract_105_features_from_landmarks(pts).reshape(1, -1)

    art = get_artifact_v3()
    model = art["calibrated_model"]

    proba = model.predict_proba(x)[0]
    order = np.argsort(proba)[::-1]

    classes = model.classes_
    top = int(order[0])
    alt = int(order[1])

    conf = float(proba[top])
    level, needs_confirmation = confidence_band(conf)

    return {
        "face_shape": str(classes[top]),
        "alternative_shape": str(classes[alt]),
        "confidence": conf,
        "alternative_confidence": float(proba[alt]),
        "confidence_level": level,
        "needs_confirmation": needs_confirmation,
        "feature_count": 105,
        "model_version": art["version"],
    }

def predict_face_shape_v3_from_bytes(data):
    rgb = np.asarray(
        Image.open(BytesIO(data)).convert("RGB")
    )
    return predict_face_shape_v3_from_rgb(rgb)
