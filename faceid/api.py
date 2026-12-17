"""HTTP and WebSocket API, plus the web UI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .engine import FaceEngine, NoFaceError

WEB = Path(__file__).parent / "web"


class Hub:
    """Pushes every enroll, delete and identification to open browsers."""

    def __init__(self):
        self.sockets: set[WebSocket] = set()

    async def send(self, kind: str, payload: dict) -> None:
        message = json.dumps({"type": kind, **payload})
        for ws in list(self.sockets):
            try:
                await ws.send_text(message)
            except Exception:
                self.sockets.discard(ws)


def create_app(engine: FaceEngine | None = None) -> FastAPI:
    app = FastAPI(title="FaceID Studio", version="2.0.0")
    app.state.engine = engine
    hub = Hub()

    def get_engine() -> FaceEngine:
        if app.state.engine is None:
            app.state.engine = FaceEngine()
        return app.state.engine

    async def read_all(files: list[UploadFile]) -> list[bytes]:
        return [await f.read() for f in files]

    @app.get("/api/health")
    async def health():
        return await run_in_threadpool(lambda: get_engine().info())

    @app.get("/api/people")
    async def people():
        return await run_in_threadpool(lambda: get_engine().people())

    @app.post("/api/people", status_code=201)
    async def enroll(name: str = Form(...), files: list[UploadFile] = File(...)):
        images = await read_all(files)
        try:
            result = await run_in_threadpool(get_engine().enroll, name, images)
        except NoFaceError as err:
            raise HTTPException(422, str(err))
        except ValueError as err:
            raise HTTPException(400, str(err))
        await hub.send("enroll", result)
        return result

    @app.post("/api/people/{person_id}/samples", status_code=201)
    async def add_samples(person_id: int, files: list[UploadFile] = File(...)):
        images = await read_all(files)
        try:
            result = await run_in_threadpool(get_engine().enroll, "", images, person_id)
        except KeyError:
            raise HTTPException(404, "No such person.")
        except NoFaceError as err:
            raise HTTPException(422, str(err))
        except ValueError as err:
            raise HTTPException(400, str(err))
        await hub.send("enroll", result)
        return result

    @app.delete("/api/people/{person_id}")
    async def delete(person_id: int):
        result = await run_in_threadpool(get_engine().delete, person_id)
        if not result:
            raise HTTPException(404, "No such person.")
        await hub.send("delete", result)
        return result

    @app.get("/api/people/{person_id}/thumb")
    async def person_thumb(person_id: int):
        data = await run_in_threadpool(get_engine().store.person_thumb, person_id)
        if not data:
            raise HTTPException(404)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=60"})

    @app.post("/api/identify")
    async def identify(file: UploadFile = File(...), record: bool = True):
        data = await file.read()
        try:
            result = await run_in_threadpool(get_engine().identify, data, record)
        except ValueError as err:
            raise HTTPException(400, str(err))
        if result["event"]:
            await hub.send("identify", {"event": result["event"]})
        return result

    @app.get("/api/events")
    async def events(limit: int = 30):
        return await run_in_threadpool(get_engine().store.events, min(max(limit, 1), 200))

    @app.get("/api/events/{event_id}/thumb")
    async def event_thumb(event_id: int):
        data = await run_in_threadpool(get_engine().store.event_thumb, event_id)
        if not data:
            raise HTTPException(404)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/map")
    async def embedding_map():
        return await run_in_threadpool(get_engine().embedding_map)

    @app.websocket("/ws")
    async def live(ws: WebSocket):
        await ws.accept()
        hub.sockets.add(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            hub.sockets.discard(ws)

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(WEB / "index.html")

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app


