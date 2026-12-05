from pathlib import Path
import math
import joblib
import numpy as np
from PIL import Image
from io import BytesIO

from services.face_shape_ml_predictor import (
    get_landmarks,
    extract_27_features_from_landmarks,
    features_to_vector,
)

ARTIFACT_PATH = Path(
    "/app/models/face_shape_ml/"
    "face_shape_svm_129_internal_local_candidate_v1.joblib"
)

_ARTIFACT = None


def get_artifact_129():
    global _ARTIFACT

    if _ARTIFACT is None:
        _ARTIFACT = joblib.load(
            ARTIFACT_PATH
        )

    return _ARTIFACT


def internal_local_from_landmarks(pts):

    p = np.asarray(
        pts,
        dtype=float
    ).copy()

    left_eye = p[36:42].mean(axis=0)
    right_eye = p[42:48].mean(axis=0)

    eye_mid = (
        left_eye + right_eye
    ) / 2.0

    d = right_eye - left_eye

    theta = math.atan2(
        d[1],
        d[0]
    )

    c = math.cos(-theta)
    s = math.sin(-theta)

    R = np.array([
        [c, -s],
        [s,  c],
    ])

    p = (
        p - eye_mid
    ) @ R.T

    q = p[17:68].copy()

    q = (
        q - q.mean(axis=0)
    )

    scale = np.sqrt(
        np.mean(
            np.sum(
                q ** 2,
                axis=1
            )
        )
    )

    if scale < 1e-9:
        raise RuntimeError(
            "Invalid internal landmark scale"
        )

    q = q / scale

    vec = q.reshape(-1)

    if len(vec) != 102:
        raise RuntimeError(
            f"Expected 102 internal features, got {len(vec)}"
        )

    if not np.all(
        np.isfinite(vec)
    ):
        raise RuntimeError(
            "Non-finite internal features"
        )

    return vec


def extract_129_features_from_landmarks(pts):

    fdict = extract_27_features_from_landmarks(
        pts
    )

    x27 = np.asarray(
        features_to_vector(fdict),
        dtype=float
    ).reshape(-1)

    if len(x27) != 27:
        raise RuntimeError(
            f"Expected 27 base features, got {len(x27)}"
        )

    x102 = internal_local_from_landmarks(
        pts
    )

    x129 = np.concatenate([
        x27,
        x102
    ])

    if len(x129) != 129:
        raise RuntimeError(
            f"Expected 129 features, got {len(x129)}"
        )

    if not np.all(
        np.isfinite(x129)
    ):
        raise RuntimeError(
            "Non-finite 129 feature vector"
        )

    return x129


def predict_face_shape_129_from_rgb(image_np):

    pts = get_landmarks(
        image_np
    )

    x129 = extract_129_features_from_landmarks(
        pts
    )

    artifact = get_artifact_129()

    pipeline = artifact[
        "pipeline"
    ]

    pred = pipeline.predict(
        x129.reshape(1, -1)
    )[0]

    return {
        "face_shape": str(pred),
        "feature_count": 129,
        "model_version": artifact[
            "version"
        ],
    }


def predict_face_shape_129_from_bytes(image_bytes):

    image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")

    image_np = np.asarray(
        image
    )

    return predict_face_shape_129_from_rgb(
        image_np
    )
