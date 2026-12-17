# FaceID Studio

Enroll a face, store its embedding, and identify people live from a webcam. A FastAPI server runs a FaceNet model trained for this project, keeps every person's 512-number embeddings in SQLite, and streams each match to an animated web console.

![FaceID Studio walkthrough](docs/assets/faceid-studio.gif)

<sub>Illustrated walkthrough with drawn faces. The real app shows your camera feed.</sub>

## What you can do

- **Enroll** someone from three webcam shots or a few uploaded photos. Each face becomes a 512-dimension vector stored with a thumbnail.
- **Identify** a face from the camera, an upload, or a drag-and-drop. You get the closest person, a similarity gauge against the match threshold, the runner-up gap, and a box drawn over the face.
- **Watch the embedding space.** Every stored face is projected to 2D (PCA), so you can see each person's cluster and where a new scan lands.
- **Follow a live feed** of matches, unknown faces and enrollments, pushed over WebSocket to every open browser.
- **Wire up a doorway.** `scripts/pi_trigger.py` lets a Raspberry Pi photoresistor trigger a scan, as the original project did.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-facenet.txt   # FastAPI, OpenCV and TensorFlow (CPU)
python -m faceid                          # http://127.0.0.1:8000
```

Open the page, press **Start camera**, switch to **Enroll**, take three shots, type a name and save. Switch back to **Identify** and press **Scan face**, or turn on **Auto-scan**.

Browsers only open the camera on `localhost` or HTTPS. From another device, upload a photo instead or put the server behind HTTPS.

No TensorFlow? `pip install -r requirements.txt` runs the same app with a tiny pixel embedder. It only recognizes near copies of the same photo, so it's for trying the UI and for tests, not for real faces.

## How it works

```mermaid
sequenceDiagram
    participant B as Browser
    participant A as FastAPI
    participant D as Haar detector
    participant M as FaceNet (512-d)
    participant S as SQLite
    B->>A: POST /api/identify (frame.jpg)
    A->>D: find faces
    D-->>A: boxes + 160x160 grayscale crops
    A->>M: embed crops
    M-->>A: unit vectors
    A->>S: load stored vectors
    A->>A: cosine similarity, best per person, threshold
    A->>S: log the event
    A-->>B: matches, box, 2D map point
    A--)B: live feed event (WebSocket)
```

| Piece | File | Notes |
| --- | --- | --- |
| Face detection | `faceid/detect.py` | OpenCV Haar cascade, largest faces first, up to 5 per frame |
| Embeddings | `faceid/embedders.py` | FaceNet SavedModel in `models/facenet-160` (grayscale 160x160 in, 512 out), L2-normalized |
| Storage | `faceid/store.py` | `people`, `samples` (float32 blobs per embedder) and `events` tables |
| Matching | `faceid/engine.py` | Cosine similarity, best sample per person, threshold and margin, PCA map |
| API and UI | `faceid/api.py`, `faceid/web/` | REST, WebSocket feed, single-page console with no build step |

On the sample photos that shipped with the original repo, two photos of the same person scored 0.73 to 0.82 and different people stayed under 0.45, so the default match bar is 0.60. Tune it with `FACEID_THRESHOLD`.

## API

| Method | Path | What it does |
| --- | --- | --- |
| `GET` | `/api/health` | Model, dimensions, threshold, counts |
| `GET` | `/api/people` | Everyone enrolled, with sample counts and an embedding signature |
| `POST` | `/api/people` | Enroll: form field `name`, one or more `files` |
| `POST` | `/api/people/{id}/samples` | Add photos to someone |
| `DELETE` | `/api/people/{id}` | Remove a person and all their embeddings |
| `POST` | `/api/identify` | Identify every face in `file`. Add `?record=false` to skip the log |
| `GET` | `/api/events` | Recent matches, unknowns and enrollments |
| `GET` | `/api/map` | 2D projection of every stored embedding |
| `WS` | `/ws` | Live stream of the same events |

```bash
curl -F name=Maya -F files=@maya1.jpg -F files=@maya2.jpg localhost:8000/api/people
curl -F file=@door.jpg localhost:8000/api/identify
```

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `FACEID_DB` | `faceid.db` | SQLite file |
| `FACEID_EMBEDDER` | `auto` | `facenet`, `pixel`, or `auto` (FaceNet when TensorFlow is installed) |
| `FACEID_DETECTOR` | `haar` | `haar`, or `none` when uploads are already cropped faces |
| `FACEID_THRESHOLD` | model default | Similarity needed for a match (FaceNet 0.60) |
| `FACEID_MODEL_DIR` | `models/facenet-160` | Another SavedModel with the same input and output |

Embeddings are stored per model, so switching models never mixes vectors from two of them.

## Raspberry Pi doorway

```bash
FACEID_URL=http://<server>:8000 python scripts/pi_trigger.py         # photoresistor on board pin 7
FACEID_URL=http://<server>:8000 python scripts/pi_trigger.py --once  # one webcam frame, no sensor
```

It learns the normal light level, scans when a shadow crosses the sensor, and prints who it saw.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests use the pixel embedder and synthetic images, so they run in a few seconds without TensorFlow. With TensorFlow installed, one more test loads the real FaceNet model.

## Privacy

Face embeddings are biometric data. Everything stays in your local SQLite file, **Remove** deletes a person's embeddings and thumbnails, and nothing is sent anywhere else. Only enroll people who agreed to it, and check the rules where you live before pointing a camera at a doorway.

## History

This started as FaceEmbedding: a FaceNet verifier with MTCNN and Haar detection, scripts that posted to a cloud endpoint, and a Raspberry Pi photoresistor trigger. That version, with its Keras models and sample images, lives on the [`legacy`](../../tree/legacy) branch (`git checkout legacy`).
