"""MediaPipe hand tracking (Tasks HandLandmarker, VIDEO mode)."""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np

import config
from .features import HAND_CONNECTIONS, landmarks_to_array, normalize_landmarks


@dataclass
class HandObservation:
    raw: np.ndarray          # (21, 3) aspect-corrected image coords
    pixels: np.ndarray       # (21, 2) pixel coords in the frame
    features: np.ndarray     # 63 normalised floats
    handedness: str          # "Left" / "Right"
    score: float


def handedness_swapped() -> bool:
    """MediaPipe's label is right only for mirrored frames; correct otherwise."""
    return (not config.FLIP_CAMERA) != config.SWAP_HANDEDNESS


def prepare_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """Apply the shared camera flip setting (used by game and calibrate)."""
    return cv2.flip(frame_bgr, 1) if config.FLIP_CAMERA else frame_bgr


def ensure_hand_model(path=config.HAND_MODEL_PATH, url=config.HAND_MODEL_URL):
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe hand model (~7.5 MB) to {path} ...")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    print("Done.")
    return path


class HandTracker:
    def __init__(self, num_hands: int = 1, min_detection: float = 0.6,
                 min_presence: float = 0.6, min_tracking: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        self._mp = mp
        model = ensure_hand_model()
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_presence,
            min_tracking_confidence=min_tracking,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_rgb: np.ndarray, timestamp_ms: int) -> list[HandObservation]:
        """frame_rgb should come from prepare_frame() so flip/label stay consistent."""
        ts = max(int(timestamp_ms), self._last_ts + 1)   # must strictly increase
        self._last_ts = ts
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(frame_rgb))
        result = self._landmarker.detect_for_video(image, ts)
        h, w = frame_rgb.shape[:2]
        aspect = w / h
        hands = []
        for lms, handed in zip(result.hand_landmarks, result.handedness):
            label = handed[0].category_name
            if handedness_swapped():
                label = "Left" if label == "Right" else "Right"
            raw = landmarks_to_array(lms, aspect)
            pixels = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)
            hands.append(HandObservation(raw, pixels, normalize_landmarks(raw, label),
                                         label, float(handed[0].score)))
        # Biggest hand first (closest to the camera).
        hands.sort(key=lambda o: -np.ptp(o.pixels[:, 0]) * np.ptp(o.pixels[:, 1]))
        return hands

    def close(self) -> None:
        self._landmarker.close()


def draw_skeleton(frame: np.ndarray, pixels: np.ndarray, color=(0, 220, 255),
                  joint_color=(255, 255, 255)) -> None:
    """Draw the 21-point skeleton onto an RGB/BGR frame in place."""
    pts = pixels.astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, 3, cv2.LINE_AA)
    for i, p in enumerate(pts):
        r = 6 if i in (4, 8, 12, 16, 20) else 4
        cv2.circle(frame, tuple(p), r, joint_color, -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(p), r, color, 1, cv2.LINE_AA)


def open_camera(index=config.CAMERA_INDEX):
    import sys
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam {index}. Is another app using it?")
    return cap
