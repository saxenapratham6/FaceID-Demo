from fastapi.testclient import TestClient

from faceid.api import create_app
from tests.conftest import face_image


def files(*images):
    return [("files", (f"f{i}.png", img, "image/png")) for i, img in enumerate(images)]


def test_full_flow_over_http(engine):
    client = TestClient(create_app(engine))
    assert client.get("/api/health").json()["embedder"] == "pixel"
    assert "FaceID Studio" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200

    with client.websocket_connect("/ws") as ws:
        res = client.post("/api/people", data={"name": "Ada"}, files=files(face_image(1), face_image(1, seed=5)))
        assert res.status_code == 201
        ada = res.json()["person"]
        assert ws.receive_json()["type"] == "enroll"

        res = client.post("/api/identify", files={"file": ("q.png", face_image(1, seed=8), "image/png")})
        body = res.json()
        assert body["faces"][0]["best"]["name"] == "Ada"
        assert body["faces"][0]["accepted"]
        live = ws.receive_json()
        assert live["type"] == "identify" and live["event"]["kind"] == "match"

    people = client.get("/api/people").json()
    assert people[0]["samples"] == 2 and len(people[0]["signature"]) == 48
    assert client.get(f"/api/people/{ada['id']}/thumb").headers["content-type"] == "image/jpeg"
    events = client.get("/api/events").json()
    assert [e["kind"] for e in events] == ["match", "enroll"]
    assert client.get(f"/api/events/{events[0]['id']}/thumb").status_code == 200
    assert len(client.get("/api/map").json()["points"]) == 2

    res = client.post(f"/api/people/{ada['id']}/samples", files=files(face_image(1, seed=11)))
    assert res.json()["added"] == 1
    assert client.delete(f"/api/people/{ada['id']}").status_code == 200
    assert client.get("/api/people").json() == []


def test_errors_are_plain(engine):
    client = TestClient(create_app(engine))
    assert client.post("/api/identify", files={"file": ("x.png", b"nope", "image/png")}).status_code == 400
    assert client.post("/api/people", data={"name": " "}, files=files(face_image(1))).status_code == 400
    assert client.delete("/api/people/42").status_code == 404
    assert client.post("/api/people/42/samples", files=files(face_image(1))).status_code == 404


def test_scan_without_recording(engine):
    client = TestClient(create_app(engine))
    client.post("/api/people", data={"name": "Ada"}, files=files(face_image(1)))
    body = client.post("/api/identify?record=false", files={"file": ("q.png", face_image(1), "image/png")}).json()
    assert body["event"] is None
    assert [e["kind"] for e in client.get("/api/events").json()] == ["enroll"]
