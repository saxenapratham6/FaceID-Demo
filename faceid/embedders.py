"""Embedders turn a face crop into a unit-length vector. Same person, nearby vectors."""

from __future__ import annotations

import importlib.util
import logging
import os
import threading

import cv2
import numpy as np

log = logging.getLogger("faceid")


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-9)).astype(np.float32)


class PixelEmbedder:
    """A tiny, dependency-free baseline: a contrast-normalized 16x16 thumbnail.

    It recognizes the same photo or near copies, not real people across lighting and pose.
    It exists so tests and CI run without TensorFlow. Use FaceNet for anything real.
    """

    name = "pixel"
    dim = 256
    default_threshold = 0.85

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        rows = []
        for crop in crops:
            small = cv2.resize(crop, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            rows.append((small - small.mean()) / max(float(small.std()), 1e-6))
        return _normalize(np.array(rows, dtype=np.float32))


class FaceNetEmbedder:
    """The FaceNet model trained for this project (160x160 grayscale in, 512 numbers out).

    The SavedModel was exported with an old Keras optimizer, so it loads through the
    TF1-style session loader, which skips the optimizer slots it can't restore.
    """

    name = "facenet"
    dim = 512
    default_threshold = 0.6

    def __init__(self, model_dir: str):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf  # imported here so the pixel path never needs TensorFlow

        self._lock = threading.Lock()
        self._graph = tf.Graph()
        with self._graph.as_default():
            self._session = tf.compat.v1.Session(graph=self._graph)
            meta = tf.compat.v1.saved_model.loader.load(self._session, ["serve"], model_dir)
        signature = meta.signature_def["serving_default"]
        self._input = next(iter(signature.inputs.values())).name
        self._output = next(iter(signature.outputs.values())).name

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        batch = np.stack([cv2.resize(c, (160, 160), interpolation=cv2.INTER_AREA) for c in crops])
        batch = (batch.astype(np.float32) / 255.0)[..., None]
        with self._lock:
            out = self._session.run(self._output, {self._input: batch})
        return _normalize(np.asarray(out, dtype=np.float32))


def make_embedder(kind: str, model_dir: str):
    if kind == "pixel":
        return PixelEmbedder()
    if kind == "facenet":
        return FaceNetEmbedder(model_dir)
    if kind == "auto":
        if importlib.util.find_spec("tensorflow") and os.path.isdir(model_dir):
            return FaceNetEmbedder(model_dir)
        log.warning("TensorFlow isn't installed, so FaceID is using the pixel embedder. "
                    "Install requirements-facenet.txt for real recognition.")
        return PixelEmbedder()
    raise ValueError(f"Unknown embedder {kind!r}; use 'auto', 'facenet' or 'pixel'.")
