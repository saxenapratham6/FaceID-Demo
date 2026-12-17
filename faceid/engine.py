"""The recognition engine: detect, embed, store, compare."""

from __future__ import annotations

import time

import cv2
import numpy as np

from .config import Settings
from .detect import Face, decode_image, make_detector
from .embedders import make_embedder
from .store import Store


class NoFaceError(ValueError):
    pass


def _thumb(face: Face, size: int = 128) -> bytes:
    crop = cv2.resize(face.color, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else b""


def _signature(vector: np.ndarray, bars: int = 48) -> list[float]:
    """Squash an embedding into a few bars for the UI's barcode, scaled to -1..1."""
    chunks = np.array_split(vector, bars)
    values = np.array([c.mean() for c in chunks])
    peak = float(np.abs(values).max()) or 1.0
    return [round(float(v / peak), 3) for v in values]


class FaceEngine:
    def __init__(self, settings: Settings | None = None, embedder=None, detector=None, store: Store | None = None):
        self.settings = settings or Settings()
        s = self.settings
        self.embedder = embedder or make_embedder(s.embedder, s.model_dir)
        self.detector = detector or make_detector(s.detector, s.cascade_path, s.max_faces)
        self.store = store or Store(s.db_path)
        self.threshold = s.threshold if s.threshold is not None else self.embedder.default_threshold

    # info ---------------------------------------------------------------
    def info(self) -> dict:
        matrix, _ = self.store.gallery(self.embedder.name)
        return {
            "embedder": self.embedder.name,
            "dim": self.embedder.dim,
            "detector": self.detector.name,
            "threshold": self.threshold,
            "people": len(self.store.list_people(self.embedder.name)),
            "samples": int(matrix.shape[0]),
        }

    def people(self) -> list[dict]:
        matrix, owners = self.store.gallery(self.embedder.name)
        out = []
        for person in self.store.list_people(self.embedder.name):
            rows = matrix[owners == person["id"]] if len(owners) else matrix[:0]
            centroid = rows.mean(axis=0) if len(rows) else np.zeros(self.embedder.dim, np.float32)
            person["signature"] = _signature(centroid)
            out.append(person)
        return out

    # enroll ---------------------------------------------------------------
    def _faces(self, data: bytes) -> list[Face]:
        faces = self.detector.detect(decode_image(data))
        if not faces:
            raise NoFaceError("No face found. Face the camera, add light, and try again.")
        return faces

    def enroll(self, name: str, images: list[bytes], person_id: int | None = None) -> dict:
        name = (name or "").strip()
        if person_id is None and not name:
            raise ValueError("Give the person a name.")
        if not images:
            raise ValueError("Add at least one photo.")
        # Use the biggest face in each photo, and fail before writing anything.
        faces = [self._faces(data)[0] for data in images]
        vectors = self.embedder.embed([f.gray for f in faces])
        if person_id is None:
            person_id = self.store.add_person(name)
        elif not self.store.get_person(person_id):
            raise KeyError(person_id)
        for face, vector in zip(faces, vectors):
            self.store.add_sample(person_id, self.embedder.name, vector, _thumb(face))
        person = self.store.get_person(person_id)
        event = self.store.add_event("enroll", person_id, person["name"], None, _thumb(faces[0]),
                                     {"samples": len(faces)})
        return {"person": person, "added": len(faces), "event": event}

    def delete(self, person_id: int) -> dict | None:
        person = self.store.get_person(person_id)
        if not person or not self.store.delete_person(person_id):
            return None
        event = self.store.add_event("delete", None, person["name"], None, None)
        return {"person": person, "event": event}

    # identify -------------------------------------------------------------
    def identify(self, data: bytes, record: bool = True) -> dict:
        started = time.perf_counter()
        image = decode_image(data)
        faces = self.detector.detect(image)
        matrix, owners = self.store.gallery(self.embedder.name)
        people = {p["id"]: p for p in self.store.list_people(self.embedder.name)}
        basis = self._basis(matrix)
        results = []
        if faces:
            vectors = self.embedder.embed([f.gray for f in faces])
            for face, vector in zip(faces, vectors):
                results.append(self._rank(face, vector, matrix, owners, people, basis))
        took_ms = round((time.perf_counter() - started) * 1000, 1)
        event = None
        if record:
            best = results[0] if results else None
            top = best["best"] if best else None
            event = self.store.add_event(
                "match" if best and best["accepted"] else ("unknown" if best else "noface"),
                top["person_id"] if best and best["accepted"] else None,
                top["name"] if best and best["accepted"] else None,
                top["score"] if top else None,
                best.pop("_thumb") if best else None,
                {"faces": len(results), "took_ms": took_ms,
                 "nearest": top["name"] if top else None},
            )
        for r in results:
            r.pop("_thumb", None)
        return {"faces": results, "took_ms": took_ms, "threshold": self.threshold,
                "image": {"width": int(image.shape[1]), "height": int(image.shape[0])}, "event": event}

    def _rank(self, face, vector, matrix, owners, people, basis) -> dict:
        matches = []
        if len(owners):
            sims = matrix @ vector
            for pid in np.unique(owners):
                person = people.get(int(pid))
                if person:
                    matches.append({"person_id": int(pid), "name": person["name"], "color": person["color"],
                                    "score": round(float(sims[owners == pid].max()), 4)})
            matches.sort(key=lambda m: m["score"], reverse=True)
        best = matches[0] if matches else None
        margin = round(best["score"] - matches[1]["score"], 4) if len(matches) > 1 else None
        x, y, w, h = face.box
        return {
            "box": {"x": x, "y": y, "w": w, "h": h},
            "matches": matches[:5],
            "best": best,
            "accepted": bool(best and best["score"] >= self.threshold),
            "margin": margin,
            "signature": _signature(vector),
            "map": self._project(vector, basis),
            "_thumb": _thumb(face),
        }

    # embedding map --------------------------------------------------------
    @staticmethod
    def _basis(matrix: np.ndarray):
        """Two principal directions of the gallery, for a flat picture of the embedding space."""
        if matrix.shape[0] < 2:
            return None
        mean = matrix.mean(axis=0)
        _, _, vt = np.linalg.svd(matrix - mean, full_matrices=False)
        axes = vt[:2] if vt.shape[0] >= 2 else np.vstack([vt[0], np.zeros_like(vt[0])])
        coords = (matrix - mean) @ axes.T
        scale = float(np.abs(coords).max()) or 1.0
        return mean, axes, scale

    @staticmethod
    def _project(vector: np.ndarray, basis) -> dict | None:
        if basis is None:
            return None
        mean, axes, scale = basis
        x, y = ((vector - mean) @ axes.T) / scale
        return {"x": round(float(np.clip(x, -1.2, 1.2)), 4), "y": round(float(np.clip(y, -1.2, 1.2)), 4)}

    def embedding_map(self) -> dict:
        matrix, owners = self.store.gallery(self.embedder.name)
        people = {p["id"]: p for p in self.store.list_people(self.embedder.name)}
        basis = self._basis(matrix)
        points = []
        for vector, pid in zip(matrix, owners):
            spot = self._project(vector, basis) or {"x": 0.0, "y": 0.0}
            person = people.get(int(pid), {})
            points.append({"person_id": int(pid), "name": person.get("name"), "color": person.get("color"), **spot})
        return {"points": points}
