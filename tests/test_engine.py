import numpy as np
import pytest

from faceid.engine import NoFaceError
from faceid.detect import HaarDetector, decode_image
from faceid.config import Settings
from tests.conftest import face_image


def test_enroll_then_identify_the_right_person(engine):
    engine.enroll("Ada", [face_image(1, seed=1), face_image(1, seed=2)])
    engine.enroll("Grace", [face_image(2, seed=1)])
    result = engine.identify(face_image(1, seed=9))
    face = result["faces"][0]
    assert face["accepted"] is True
    assert face["best"]["name"] == "Ada"
    assert face["matches"][0]["score"] > face["matches"][1]["score"]
    assert face["margin"] > 0.3
    assert result["event"]["kind"] == "match"


def test_stranger_is_unknown_and_logged(engine):
    engine.enroll("Ada", [face_image(1)])
    result = engine.identify(face_image(7))
    face = result["faces"][0]
    assert face["accepted"] is False
    assert face["best"]["name"] == "Ada"  # still reports the nearest person
    assert result["event"]["kind"] == "unknown"
    assert result["event"]["detail"]["nearest"] == "Ada"


def test_identify_with_empty_gallery(engine):
    result = engine.identify(face_image(1))
    assert result["faces"][0]["best"] is None
    assert result["faces"][0]["accepted"] is False


def test_embeddings_are_unit_length_and_stored(engine):
    engine.enroll("Ada", [face_image(1, seed=1), face_image(1, seed=2), face_image(1, seed=3)])
    matrix, owners = engine.store.gallery("pixel")
    assert matrix.shape == (3, 256)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)
    assert set(owners) == {1}


def test_add_samples_and_delete(engine):
    ada = engine.enroll("Ada", [face_image(1)])["person"]
    engine.enroll("", [face_image(1, seed=4)], person_id=ada["id"])
    assert engine.people()[0]["samples"] == 2
    assert engine.delete(ada["id"])["person"]["name"] == "Ada"
    assert engine.people() == []
    assert engine.store.gallery("pixel")[0].shape[0] == 0
    assert engine.delete(ada["id"]) is None


def test_bad_input(engine):
    with pytest.raises(ValueError):
        engine.enroll("", [face_image(1)])
    with pytest.raises(ValueError):
        engine.enroll("Ada", [])
    with pytest.raises(ValueError):
        decode_image(b"not an image")
    with pytest.raises(KeyError):
        engine.enroll("", [face_image(1)], person_id=99)


def test_embedding_map_has_a_point_per_sample(engine):
    engine.enroll("Ada", [face_image(1, seed=1), face_image(1, seed=2)])
    engine.enroll("Grace", [face_image(2, seed=1)])
    points = engine.embedding_map()["points"]
    assert len(points) == 3
    assert all(-1.01 <= p["x"] <= 1.01 and -1.01 <= p["y"] <= 1.01 for p in points)
    ada = [p for p in points if p["name"] == "Ada"]
    grace = [p for p in points if p["name"] == "Grace"][0]
    gap_within = abs(ada[0]["x"] - ada[1]["x"]) + abs(ada[0]["y"] - ada[1]["y"])
    gap_between = abs(ada[0]["x"] - grace["x"]) + abs(ada[0]["y"] - grace["y"])
    assert gap_within < gap_between


def test_haar_finds_no_face_in_noise(tmp_path):
    detector = HaarDetector(Settings().cascade_path)
    assert detector.detect(decode_image(face_image(3))) == []


def test_no_face_error_when_detector_finds_nothing(tmp_path):
    from faceid import FaceEngine
    from faceid.embedders import PixelEmbedder

    engine = FaceEngine(Settings(db_path=str(tmp_path / "f.db")), embedder=PixelEmbedder(),
                        detector=HaarDetector(Settings().cascade_path))
    with pytest.raises(NoFaceError):
        engine.enroll("Ada", [face_image(1)])
    assert engine.people() == []  # nothing half-written


def test_facenet_embeds_when_tensorflow_is_installed():
    pytest.importorskip("tensorflow")
    from faceid.embedders import FaceNetEmbedder

    model = FaceNetEmbedder(Settings().model_dir)
    crops = [np.random.default_rng(i).integers(0, 255, (200, 200), dtype=np.uint8) for i in range(2)]
    out = model.embed(crops)
    assert out.shape == (2, 512)
    assert np.allclose(np.linalg.norm(out, axis=1), 1, atol=1e-4)
