"""Turn MediaPipe face-mesh landmarks (478 points, iris refined) into gaze features.

Feature vector (order matters, calibration depends on it):
    0 hr     horizontal iris position inside the eye (averaged over both eyes)
    1 vr     vertical iris position relative to the line between the eye corners
    2 ear    eye openness (eye aspect ratio) - also helps vertical gaze
    3 yaw    head turn proxy (nose position between the cheeks)
    4 pitch  head tilt proxy (nose position between forehead and chin)
    5 fx     face x position in the camera frame (0-1)
    6 fy     face y position in the camera frame (0-1)
    7 vl     vertical iris position relative to the MIDDLE OF THE EYELIDS (helps when looking up, where the
             upper lid covers part of the iris)
    8 ew     eye width as a fraction of the frame width (a distance-to-camera proxy)
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

# left-in-image corner, right-in-image corner, iris centre, six EAR points
# EAR points: outer corner, upper1, upper2, inner corner, lower2, lower1
_EYE_A = dict(left=33, right=133, iris=468, ear=(33, 160, 158, 133, 153, 144))
_EYE_B = dict(left=362, right=263, iris=473, ear=(362, 385, 387, 263, 373, 380))

NOSE, CHEEK_L, CHEEK_R, FOREHEAD, CHIN = 1, 234, 454, 10, 152
N_LANDMARKS = 478
VECTOR_SIZE = 9


@dataclass
class FaceFeatures:
    vector: np.ndarray   # shape (9,)
    ear: float           # average eye aspect ratio
    yaw: float           # ~0 when facing the screen
    pitch: float
    landmarks: Optional[np.ndarray] = None   # (478, 2) normalised landmarks, used only to draw the camera overlay


def _eye(pts, spec):
    lc, rc, iris = pts[spec["left"]], pts[spec["right"]], pts[spec["iris"]]
    v = rc - lc
    w = float(np.linalg.norm(v))
    if w < 1e-6:
        raise ValueError("degenerate eye")
    u = v / w
    n = np.array([-u[1], u[0]])          # perpendicular, roll-invariant "down"
    d = iris - (lc + rc) / 2.0
    hr, vr = float(d @ u) / w, float(d @ n) / w
    p = pts[list(spec["ear"])]
    ear = (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2.0 * np.linalg.norm(p[0] - p[3]))
    lid_mid = ((p[1] + p[2]) / 2.0 + (p[4] + p[5]) / 2.0) / 2.0          # middle between upper and lower lid
    vl = float((iris - lid_mid) @ n) / w
    return hr, vr, float(ear), vl, w


def extract_features(landmarks, width, height):
    """landmarks: (478, 2+) array of normalised MediaPipe coordinates. Returns FaceFeatures or None."""
    lm = np.asarray(landmarks, dtype=float)
    if lm.ndim != 2 or lm.shape[0] < N_LANDMARKS:
        return None
    norm = lm[:, :2]
    px = norm * np.array([width, height], dtype=float)   # pixel space keeps angles correct
    try:
        hr_a, vr_a, ear_a, vl_a, w_a = _eye(px, _EYE_A)
        hr_b, vr_b, ear_b, vl_b, w_b = _eye(px, _EYE_B)
    except ValueError:
        return None

    cheek_w = norm[CHEEK_R, 0] - norm[CHEEK_L, 0]
    face_h = norm[CHIN, 1] - norm[FOREHEAD, 1]
    if abs(cheek_w) < 1e-6 or abs(face_h) < 1e-6:
        return None
    yaw = float((norm[NOSE, 0] - norm[CHEEK_L, 0]) / cheek_w - 0.5)
    pitch = float((norm[NOSE, 1] - norm[FOREHEAD, 1]) / face_h - 0.5)
    ear = (ear_a + ear_b) / 2.0
    vec = np.array([(hr_a + hr_b) / 2.0, (vr_a + vr_b) / 2.0, ear, yaw, pitch,
                    norm[NOSE, 0], norm[NOSE, 1], (vl_a + vl_b) / 2.0, (w_a + w_b) / 2.0 / float(width)])
    if not np.all(np.isfinite(vec)):
        return None
    return FaceFeatures(vector=vec, ear=float(ear), yaw=yaw, pitch=pitch, landmarks=norm.copy())
