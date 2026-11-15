"""Thin wrapper around MediaPipe Face Mesh (legacy 'solutions' API, bundled model, offline)."""
import cv2

from .features import extract_features


class FaceLandmarker:
    def __init__(self):
        try:
            import mediapipe as mp
            face_mesh = mp.solutions.face_mesh
        except (ImportError, AttributeError) as e:
            raise RuntimeError(
                "MediaPipe face mesh is unavailable. Use Python 3.9-3.12 and run:\n"
                "    pip install -r requirements.txt   (pins mediapipe==0.10.21)"
            ) from e
        self._mesh = face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def process(self, bgr_frame):
        """Return FaceFeatures for the first face, or None if no face is found."""
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self._mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        lm = res.multi_face_landmarks[0].landmark
        pts = [(p.x, p.y, p.z) for p in lm]
        return extract_features(pts, w, h)

    def close(self):
        self._mesh.close()
