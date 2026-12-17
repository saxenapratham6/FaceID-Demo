import cv2
import numpy as np
import pytest

from faceid import FaceEngine, Settings
from faceid.detect import WholeImageDetector
from faceid.embedders import PixelEmbedder


def face_image(person: int, noise: float = 6.0, seed: int = 0) -> bytes:
    """A stand-in 'face' per person: a fixed random pattern, plus a little camera noise."""
    base = np.random.default_rng(1000 + person).integers(0, 255, (16, 16), dtype=np.uint8)
    img = cv2.resize(base, (128, 128), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    img += np.random.default_rng(seed).normal(0, noise, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    assert ok
    return buf.tobytes()


@pytest.fixture
def engine(tmp_path):
    settings = Settings(db_path=str(tmp_path / "faces.db"), embedder="pixel", detector="none")
    return FaceEngine(settings, embedder=PixelEmbedder(), detector=WholeImageDetector())
