from pathlib import Path
import math
import joblib
import numpy as np

from services.face_shape_ml_predictor import (
    get_landmarks,
    extract_27_features_from_landmarks,
    features_to_vector,
)

ARTIFACT_PATH = Path(
    "/app/models/face_shape_ml/"
    "face_shape_129_internal_local_calibrated_candidate_v2.joblib"
)

_ARTIFACT = None


def get_artifact_v2():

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

    if p.shape != (68, 2):
        raise RuntimeError(
            f"Unexpected landmark shape: {p.shape}"
        )

    left_eye = p[36:42].mean(axis=0)
    right_eye = p[42:48].mean(axis=0)

    eye_mid = (
        left_eye + right_eye
    ) / 2.0

    d = (
        right_eye - left_eye
    )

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

    q -= q.mean(
        axis=0
    )

    scale = np.sqrt(
        np.mean(
            np.sum(
                q ** 2,
                axis=1
            )
        )
    )

    if (
        not np.isfinite(scale)
        or scale < 1e-9
    ):
        raise RuntimeError(
            f"Invalid scale: {scale}"
        )

    q /= scale

    out = q.reshape(-1)

    if out.shape != (102,):
        raise RuntimeError(
            f"Unexpected x102 shape: {out.shape}"
        )

    return out


def extract_129_features_from_landmarks(pts):

    fdict = (
        extract_27_features_from_landmarks(
            pts
        )
    )

    x27 = np.asarray(
        features_to_vector(
            fdict
        ),
        dtype=float
    ).reshape(-1)

    if x27.shape != (27,):
        raise RuntimeError(
            f"Unexpected x27 shape: {x27.shape}"
        )

    x102 = internal_local_from_landmarks(
        pts
    )

    x129 = np.concatenate([
        x27,
        x102
    ])

    if x129.shape != (129,):
        raise RuntimeError(
            f"Unexpected x129 shape: {x129.shape}"
        )

    return x129


def confidence_band(
    confidence,
    artifact
):

    policy = artifact[
        "confidence_policy"
    ]

    high_min = policy[
        "high"
    ]["min_inclusive"]

    medium_min = policy[
        "medium"
    ]["min_inclusive"]

    if confidence >= high_min:
        return (
            "high",
            False
        )

    if confidence >= medium_min:
        return (
            "medium",
            True
        )

    return (
        "low",
        True
    )


def predict_face_shape_v2_from_rgb(image_np):

    artifact = get_artifact_v2()

    pts = get_landmarks(
        image_np
    )

    x129 = extract_129_features_from_landmarks(
        pts
    )

    model = artifact[
        "calibrated_model"
    ]

    prob = model.predict_proba(
        x129.reshape(
            1,
            -1
        )
    )[0]

    classes = model.classes_

    order = np.argsort(
        prob
    )[::-1]

    top1 = order[0]
    top2 = order[1]

    face_shape = str(
        classes[top1]
    )

    alternative_shape = str(
        classes[top2]
    )

    confidence = float(
        prob[top1]
    )

    alternative_confidence = float(
        prob[top2]
    )

    band, needs_confirmation = confidence_band(
        confidence,
        artifact
    )

    return {
        "face_shape": face_shape,
        "alternative_shape": alternative_shape,
        "confidence": confidence,
        "alternative_confidence": alternative_confidence,
        "confidence_level": band,
        "needs_confirmation": needs_confirmation,
        "feature_count": 129,
        "model_version": artifact[
            "version"
        ],
    }


def predict_face_shape_v2_from_bytes(
    image_bytes
):

    import cv2

    arr = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    bgr = cv2.imdecode(
        arr,
        cv2.IMREAD_COLOR
    )

    if bgr is None:
        raise RuntimeError(
            "Could not decode image"
        )

    rgb = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2RGB
    )

    return predict_face_shape_v2_from_rgb(
        rgb
    )
