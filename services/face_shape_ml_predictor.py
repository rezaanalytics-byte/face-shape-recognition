
from pathlib import Path
from io import BytesIO

import joblib
import numpy as np
from PIL import Image

from services.face_shape_service_largest_box import (
    get_landmarks,
    distance,
    angle,
)

MODEL_PATH = Path(
    "/app/models/face_shape_ml/face_shape_svm_27_v1.joblib"
)

_ARTIFACT = None


def get_artifact():
    global _ARTIFACT

    if _ARTIFACT is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {MODEL_PATH}"
            )

        _ARTIFACT = joblib.load(MODEL_PATH)

        required = {
            "pipeline",
            "feature_names",
            "labels",
            "version",
        }

        missing = required - set(_ARTIFACT.keys())

        if missing:
            raise RuntimeError(
                f"Invalid model artifact. Missing keys: {sorted(missing)}"
            )

        if len(_ARTIFACT["feature_names"]) != 27:
            raise RuntimeError(
                "Expected 27 model features"
            )

    return _ARTIFACT


def safe_ratio(a, b):
    return float(a / b) if abs(b) > 1e-12 else 0.0


def midpoint(a, b):
    return (
        np.asarray(a, dtype=float)
        + np.asarray(b, dtype=float)
    ) / 2.0


def polyline_length(pts, start, end):
    return sum(
        distance(pts[i], pts[i + 1])
        for i in range(start, end)
    )


def extract_27_features_from_landmarks(pts):

    # --------------------------------------------------
    # Original 24 features
    # --------------------------------------------------

    w0 = distance(pts[0], pts[16])
    w1 = distance(pts[1], pts[15])
    w2 = distance(pts[2], pts[14])
    w3 = distance(pts[3], pts[13])
    w4 = distance(pts[4], pts[12])
    w5 = distance(pts[5], pts[11])
    w6 = distance(pts[6], pts[10])

    upper_width = distance(
        pts[17],
        pts[26]
    )

    upper_mid = midpoint(
        pts[19],
        pts[24]
    )

    face_height = distance(
        upper_mid,
        pts[8]
    )

    nose_chin = distance(
        pts[30],
        pts[8]
    )

    chin_base = distance(
        pts[7],
        pts[9]
    )

    chin_wide = distance(
        pts[6],
        pts[10]
    )

    chin_mid = midpoint(
        pts[6],
        pts[10]
    )

    chin_depth = distance(
        chin_mid,
        pts[8]
    )

    chin_angle = angle(
        pts[6],
        pts[8],
        pts[10]
    )

    broad_chin_angle = angle(
        pts[5],
        pts[8],
        pts[11]
    )

    jaw_corner_angle = (
        angle(
            pts[3],
            pts[4],
            pts[5]
        )
        +
        angle(
            pts[11],
            pts[12],
            pts[13]
        )
    ) / 2.0

    inner_jaw_angle = (
        angle(
            pts[5],
            pts[6],
            pts[7]
        )
        +
        angle(
            pts[9],
            pts[10],
            pts[11]
        )
    ) / 2.0

    arc = polyline_length(
        pts,
        0,
        16
    )

    # --------------------------------------------------
    # Selected engineered feature #25
    # --------------------------------------------------

    chin_vs_broad_ratio = safe_ratio(
        chin_angle,
        broad_chin_angle
    )

    # --------------------------------------------------
    # Selected V4 feature #26
    # --------------------------------------------------

    outer_jaw_angle = (
        angle(
            pts[0],
            pts[1],
            pts[2]
        )
        +
        angle(
            pts[14],
            pts[15],
            pts[16]
        )
    ) / 2.0

    # --------------------------------------------------
    # Selected V4 feature #27
    # --------------------------------------------------

    near_chin_angle = (
        angle(
            pts[6],
            pts[7],
            pts[8]
        )
        +
        angle(
            pts[8],
            pts[9],
            pts[10]
        )
    ) / 2.0

    features = {
        "face_width_height":
            safe_ratio(w0, face_height),

        "cheek_width_height":
            safe_ratio(w2, face_height),

        "jaw_width_height":
            safe_ratio(w4, face_height),

        "upper_width_height":
            safe_ratio(
                upper_width,
                face_height
            ),

        "cheek_face_ratio":
            safe_ratio(w2, w0),

        "jaw_face_ratio":
            safe_ratio(w4, w0),

        "upper_face_ratio":
            safe_ratio(
                upper_width,
                w0
            ),

        "jaw_cheek_ratio":
            safe_ratio(w4, w2),

        "upper_cheek_ratio":
            safe_ratio(
                upper_width,
                w2
            ),

        "upper_jaw_ratio":
            safe_ratio(
                upper_width,
                w4
            ),

        "jaw_1_ratio":
            safe_ratio(w1, w2),

        "jaw_3_ratio":
            safe_ratio(w3, w2),

        "jaw_4_ratio":
            safe_ratio(w4, w2),

        "jaw_5_ratio":
            safe_ratio(w5, w2),

        "jaw_6_ratio":
            safe_ratio(w6, w2),

        "chin_base_ratio":
            safe_ratio(
                chin_base,
                w2
            ),

        "chin_wide_ratio":
            safe_ratio(
                chin_wide,
                w2
            ),

        "chin_depth_ratio":
            safe_ratio(
                chin_depth,
                w2
            ),

        "nose_chin_ratio":
            safe_ratio(
                nose_chin,
                face_height
            ),

        "jaw_arc_face_ratio":
            safe_ratio(
                arc,
                w0
            ),

        "chin_angle":
            chin_angle,

        "broad_chin_angle":
            broad_chin_angle,

        "jaw_corner_angle":
            jaw_corner_angle,

        "inner_jaw_angle":
            inner_jaw_angle,

        "chin_vs_broad_ratio":
            chin_vs_broad_ratio,

        "outer_jaw_angle":
            outer_jaw_angle,

        "near_chin_angle":
            near_chin_angle,
    }

    return features


def features_to_vector(features):

    artifact = get_artifact()

    feature_names = artifact[
        "feature_names"
    ]

    missing = [
        name
        for name in feature_names
        if name not in features
    ]

    if missing:
        raise RuntimeError(
            f"Missing predictor features: {missing}"
        )

    vector = np.array(
        [
            features[name]
            for name in feature_names
        ],
        dtype=float
    ).reshape(1, -1)

    if vector.shape != (1, 27):
        raise RuntimeError(
            f"Unexpected feature shape: {vector.shape}"
        )

    if not np.isfinite(vector).all():
        raise RuntimeError(
            "Non-finite feature values detected"
        )

    return vector


def predict_face_shape_from_rgb(image_np):

    artifact = get_artifact()

    pts = get_landmarks(
        image_np
    )

    features = (
        extract_27_features_from_landmarks(
            pts
        )
    )

    vector = features_to_vector(
        features
    )

    pipeline = artifact[
        "pipeline"
    ]

    prediction = pipeline.predict(
        vector
    )[0]

    svc = pipeline.named_steps[
        "svc"
    ]

    decision = pipeline.decision_function(
        vector
    )[0]

    classes = list(
        svc.classes_
    )

    if len(decision) != len(classes):
        raise RuntimeError(
            "Unexpected decision function shape"
        )

    scores = {
        str(label): float(score)
        for label, score in zip(
            classes,
            decision
        )
    }

    return {
        "face_shape":
            str(prediction),

        "model_version":
            artifact["version"],

        "feature_count":
            len(
                artifact["feature_names"]
            ),

        "scores":
            scores,

        "features":
            features,
    }


def predict_face_shape_from_bytes(
    image_bytes: bytes
):

    image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")

    image_np = np.array(
        image
    )

    return predict_face_shape_from_rgb(
        image_np
    )
