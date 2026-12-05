from io import BytesIO
from pathlib import Path
import math

import cv2
import numpy as np
from PIL import Image


CASCADE_PATH = Path(
    "/app/models/opencv/haarcascade_frontalface_default.xml"
)

LBF_MODEL_PATH = Path(
    "/app/models/facemark/lbfmodel_68.yaml"
)


# Load heavy OpenCV models only once per Python process.
_FACE_CASCADE = None
_FACEMARK = None


def get_face_cascade():
    global _FACE_CASCADE

    if _FACE_CASCADE is None:
        cascade = cv2.CascadeClassifier(
            str(CASCADE_PATH)
        )

        if cascade.empty():
            raise RuntimeError(
                "Face cascade could not be loaded"
            )

        _FACE_CASCADE = cascade

    return _FACE_CASCADE


def get_facemark():
    global _FACEMARK

    if _FACEMARK is None:
        facemark = cv2.face.createFacemarkLBF()

        facemark.loadModel(
            str(LBF_MODEL_PATH)
        )

        _FACEMARK = facemark

    return _FACEMARK


def distance(p1, p2):
    return math.dist(
        (float(p1[0]), float(p1[1])),
        (float(p2[0]), float(p2[1]))
    )


def angle(a, b, c):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    denominator = (
        np.linalg.norm(ba)
        * np.linalg.norm(bc)
    )

    if denominator == 0:
        return 0.0

    cosine = np.dot(ba, bc) / denominator

    cosine = np.clip(
        cosine,
        -1.0,
        1.0
    )

    return math.degrees(
        math.acos(cosine)
    )


def get_landmarks(image_np):

    gray = cv2.cvtColor(
        image_np,
        cv2.COLOR_RGB2GRAY
    )

    cascade = get_face_cascade()

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    if len(faces) == 0:
        raise ValueError("No face detected")

    # EXPERIMENTAL: choose the largest detected bounding box.
    largest_index = max(
        range(len(faces)),
        key=lambda i: int(faces[i][2]) * int(faces[i][3])
    )
    faces = faces[[largest_index]]

    facemark = get_facemark()

    ok, landmarks = facemark.fit(
        gray,
        faces
    )

    if not ok or len(landmarks) != 1:
        raise RuntimeError(
            "Facial landmark detection failed"
        )

    points = landmarks[0][0]

    if len(points) != 68:
        raise RuntimeError(
            f"Expected 68 landmarks, got {len(points)}"
        )

    return points


def analyze_face_shape(image_bytes: bytes):

    image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")

    image_np = np.array(image)

    pts = get_landmarks(
        image_np
    )

    # Approximate upper-face width.
    # 17 and 26 are outer eyebrow-region landmarks.
    upper_width = distance(
        pts[17],
        pts[26]
    )

    # Broad face width.
    face_width = distance(
        pts[0],
        pts[16]
    )

    # Approximate cheekbone width.
    cheek_width = distance(
        pts[2],
        pts[14]
    )

    # More moderate jaw-width measurement.
    jaw_width = distance(
        pts[4],
        pts[12]
    )

    # Face length: eyebrow region to chin.
    upper_mid = (
        pts[19] + pts[24]
    ) / 2.0

    face_height = distance(
        upper_mid,
        pts[8]
    )

    # Chin angle:
    # smaller angle = sharper chin
    chin_angle = angle(
        pts[6],
        pts[8],
        pts[10]
    )

    width_height_ratio = (
        cheek_width / face_height
        if face_height
        else 0
    )

    jaw_cheek_ratio = (
        jaw_width / cheek_width
        if cheek_width
        else 0
    )

    upper_cheek_ratio = (
        upper_width / cheek_width
        if cheek_width
        else 0
    )

    # -------------------------------------------------
    # Baseline classification
    # -------------------------------------------------

    # Long face + balanced widths
    if (
        width_height_ratio < 0.88
        and jaw_cheek_ratio >= 0.72
    ):
        face_shape = "oval"
        confidence = 0.72

    # Broad face with softer / wider chin
    elif (
        width_height_ratio >= 0.94
        and chin_angle >= 105
        and jaw_cheek_ratio >= 0.72
    ):
        face_shape = "round"
        confidence = 0.69

    # Broad face + strong jaw
    elif (
        width_height_ratio >= 0.90
        and jaw_cheek_ratio >= 0.82
        and chin_angle < 110
    ):
        face_shape = "square"
        confidence = 0.68

    # Upper face wider than jaw + pointed chin
    elif (
        upper_cheek_ratio >= 0.72
        and jaw_cheek_ratio < 0.75
        and chin_angle < 100
    ):
        face_shape = "heart"
        confidence = 0.66

    # Cheek region dominant + narrower upper/lower face
    elif (
        jaw_cheek_ratio < 0.78
        and upper_cheek_ratio < 0.75
    ):
        face_shape = "diamond"
        confidence = 0.64

    else:
        face_shape = "oval"
        confidence = 0.55

    return {
        "face_shape": face_shape,
        "confidence": confidence,

        "metrics": {
            "upper_width": round(
                upper_width,
                2
            ),

            "face_width": round(
                face_width,
                2
            ),

            "cheek_width": round(
                cheek_width,
                2
            ),

            "jaw_width": round(
                jaw_width,
                2
            ),

            "face_height": round(
                face_height,
                2
            ),

            "width_height_ratio": round(
                width_height_ratio,
                3
            ),

            "jaw_cheek_ratio": round(
                jaw_cheek_ratio,
                3
            ),

            "upper_cheek_ratio": round(
                upper_cheek_ratio,
                3
            ),

            "chin_angle": round(
                chin_angle,
                2
            )
        }
    }