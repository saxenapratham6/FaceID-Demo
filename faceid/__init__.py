"""FaceID Studio: enroll faces, store their embeddings, identify people live."""

from .config import Settings
from .engine import FaceEngine

__all__ = ["Settings", "FaceEngine"]
__version__ = "2.0.0"
