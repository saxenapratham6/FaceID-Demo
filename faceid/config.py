"""Settings, read from environment variables so the server and scripts agree."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


def _env_float(name: str) -> float | None:
    value = os.getenv(name)
    return float(value) if value not in (None, "") else None


@dataclass
class Settings:
    # Where people, embeddings and the event log live.
    db_path: str = field(default_factory=lambda: os.getenv("FACEID_DB", str(ROOT / "faceid.db")))
    # "auto" uses FaceNet when TensorFlow is installed, otherwise the pixel embedder.
    embedder: str = field(default_factory=lambda: os.getenv("FACEID_EMBEDDER", "auto"))
    # "haar" finds faces in a frame; "none" treats the whole image as one face (already cropped).
    detector: str = field(default_factory=lambda: os.getenv("FACEID_DETECTOR", "haar"))
    # Cosine similarity needed to call something a match. None means the embedder's default.
    threshold: float | None = field(default_factory=lambda: _env_float("FACEID_THRESHOLD"))
    model_dir: str = field(default_factory=lambda: os.getenv("FACEID_MODEL_DIR", str(MODELS / "facenet-160")))
    cascade_path: str = str(MODELS / "haarcascade_frontalface_default.xml")
    max_faces: int = 5
