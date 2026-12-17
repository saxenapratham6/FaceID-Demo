"""Run the studio: python -m faceid"""

import argparse
import logging

import uvicorn

from .api import create_app
from .engine import FaceEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="FaceID Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    engine = FaceEngine()  # load the model up front so the first scan is fast
    app = create_app(engine)
    print(f"FaceID Studio on http://{args.host}:{args.port}  (embedder: {engine.embedder.name})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
