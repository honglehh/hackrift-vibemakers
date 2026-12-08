"""Face position for word signs: where is the signer's face in the picture?

Word signs are made at a place on the body - FATHER at the forehead, MOTHER at
the chin, PLEASE on the chest. MediaPipe's BlazeFace detector gives the face
box and six key points; sign positions are then measured from the nose in
face-heights, so they work at any distance from the camera.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass

import numpy as np

import config


@dataclass
class Face:
    nose: np.ndarray          # (x, y) pixels
    height: float             # face box height in pixels (the unit for places)
    box: tuple                # (x, y, w, h) pixels
    t: float = 0.0            # when it was seen

    def rel(self, xy) -> tuple[float, float]:
        """A pixel position in face units: (sideways, down) from the nose."""
        return ((float(xy[0]) - self.nose[0]) / self.height,
                (float(xy[1]) - self.nose[1]) / self.height)

    def at(self, u: float, v: float) -> tuple[float, float]:
        """Face units -> pixels."""
        return (self.nose[0] + u * self.height, self.nose[1] + v * self.height)


def ensure_face_model(path=config.FACE_MODEL_PATH, url=config.FACE_MODEL_URL):
    if path.exists() and path.stat().st_size > 50_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe face detector (~230 KB) to {path} ...")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    return path


class FaceTracker:
    """BlazeFace in VIDEO mode. Keeps the last face for ``keep`` seconds, because
    a hand in front of the face (FATHER, THANK YOU) often hides it."""

    def __init__(self, keep: float = 1.5, min_detection: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        self._mp = mp
        model = ensure_face_model()
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            min_detection_confidence=min_detection)
        self._det = vision.FaceDetector.create_from_options(options)
        self._last_ts = -1
        self.keep = keep
        self.face: Face | None = None

    def process(self, frame_rgb: np.ndarray, timestamp_ms: int, now: float) -> Face | None:
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(frame_rgb))
        result = self._det.detect_for_video(image, ts)
        h, w = frame_rgb.shape[:2]
        best = None
        for d in result.detections or []:
            bb = d.bounding_box
            if best is None or bb.width * bb.height > best[0].width * best[0].height:
                best = (bb, d.keypoints)
        if best is not None:
            bb, kps = best
            if kps and len(kps) >= 3:
                nose = np.array([kps[2].x * w, kps[2].y * h], dtype=float)
            else:
                nose = np.array([bb.origin_x + bb.width / 2, bb.origin_y + bb.height * 0.55])
            self.face = Face(nose, float(max(bb.height, 1)), (bb.origin_x, bb.origin_y,
                                                                bb.width, bb.height), now)
        elif self.face is not None and now - self.face.t > self.keep:
            self.face = None
        return self.face

    def close(self) -> None:
        self._det.close()
