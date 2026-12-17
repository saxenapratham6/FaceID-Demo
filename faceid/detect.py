"""Decode images and find faces in them."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Face:
    box: tuple[int, int, int, int]  # x, y, w, h in the original image
    gray: np.ndarray  # square grayscale crop, uint8
    color: np.ndarray  # square BGR crop for thumbnails, uint8


def decode_image(data: bytes) -> np.ndarray:
    """Turn uploaded bytes into a BGR image, or raise ValueError."""
    if not data:
        raise ValueError("The image is empty.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("That file isn't an image OpenCV can read (try JPEG or PNG).")
    return image


def _square_crop(image: np.ndarray, box: tuple[int, int, int, int], pad: float) -> np.ndarray:
    x, y, w, h = box
    side = int(max(w, h) * (1 + pad))
    cx, cy = x + w // 2, y + h // 2
    x0, y0 = max(cx - side // 2, 0), max(cy - side // 2, 0)
    x1, y1 = min(x0 + side, image.shape[1]), min(y0 + side, image.shape[0])
    return image[y0:y1, x0:x1]


class HaarDetector:
    """OpenCV's frontal-face Haar cascade. Fast, CPU only, good enough for a webcam demo."""

    name = "haar"

    def __init__(self, cascade_path: str, max_faces: int = 5):
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"Couldn't load the face cascade at {cascade_path}")
        self.max_faces = max_faces

    def detect(self, image: np.ndarray) -> list[Face]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        min_side = max(40, min(gray.shape) // 10)
        boxes = self.cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(min_side, min_side))
        boxes = sorted((tuple(int(v) for v in b) for b in boxes), key=lambda b: b[2] * b[3], reverse=True)
        faces = []
        for box in boxes[: self.max_faces]:
            faces.append(Face(box, _square_crop(gray, box, 0.0), _square_crop(image, box, 0.25)))
        return faces


class WholeImageDetector:
    """Treats the whole image as one face. Use it when uploads are already cropped."""

    name = "none"

    def detect(self, image: np.ndarray) -> list[Face]:
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        box = (0, 0, w, h)
        return [Face(box, _square_crop(gray, box, 0.0), _square_crop(image, box, 0.0))]


def make_detector(kind: str, cascade_path: str, max_faces: int = 5):
    if kind == "haar":
        return HaarDetector(cascade_path, max_faces)
    if kind == "none":
        return WholeImageDetector()
    raise ValueError(f"Unknown detector {kind!r}; use 'haar' or 'none'.")
