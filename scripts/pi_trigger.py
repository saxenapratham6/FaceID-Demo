"""Raspberry Pi doorway trigger.

A photoresistor on GPIO pin 7 notices when someone steps in front of the camera,
grabs a frame and asks FaceID Studio who it is. The original project did the same
against a now-retired cloud endpoint; this version talks to your own server.

    FACEID_URL=http://192.168.1.20:8000 python scripts/pi_trigger.py
    python scripts/pi_trigger.py --once        # no sensor: one frame from the webcam
"""

from __future__ import annotations

import argparse
import os
import time

import cv2
import requests

URL = os.getenv("FACEID_URL", "http://127.0.0.1:8000").rstrip("/")


def light_level(pin: int) -> float:
    """Time (ms) for the RC circuit to charge. Bigger means darker, so a shadow raises it."""
    import RPi.GPIO as GPIO  # only on the Pi

    GPIO.setup(pin, GPIO.OUT)
    GPIO.output(pin, GPIO.LOW)
    time.sleep(0.1)
    GPIO.setup(pin, GPIO.IN)
    start = time.time()
    while GPIO.input(pin) == GPIO.LOW and time.time() - start < 1:
        pass
    return (time.time() - start) * 1000


def scan(camera: cv2.VideoCapture) -> None:
    for _ in range(3):  # let auto exposure settle
        camera.read()
    ok, frame = camera.read()
    if not ok:
        print("Camera returned no frame.")
        return
    _, jpg = cv2.imencode(".jpg", frame)
    res = requests.post(f"{URL}/api/identify", files={"file": ("frame.jpg", jpg.tobytes(), "image/jpeg")}, timeout=20)
    res.raise_for_status()
    faces = res.json()["faces"]
    if not faces:
        print("No face in view.")
    for face in faces:
        best = face["best"]
        if face["accepted"]:
            print(f"Hello, {best['name']} ({best['score']:.2f})")
        else:
            print("Unknown visitor" + (f" (closest: {best['name']} {best['score']:.2f})" if best else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pin", type=int, default=7, help="board pin wired to the photoresistor")
    parser.add_argument("--jump", type=float, default=1.6, help="how much darker than normal counts as someone there")
    parser.add_argument("--once", action="store_true", help="skip the sensor and scan one frame")
    args = parser.parse_args()

    camera = cv2.VideoCapture(0)
    if args.once:
        scan(camera)
        return

    import RPi.GPIO as GPIO

    GPIO.setmode(GPIO.BOARD)
    baseline = sum(light_level(args.pin) for _ in range(5)) / 5
    print(f"Watching the doorway (baseline {baseline:.0f} ms). Ctrl+C to stop.")
    try:
        while True:
            level = light_level(args.pin)
            if level > baseline * args.jump:
                scan(camera)
                time.sleep(3)  # one scan per visit
            else:
                baseline = baseline * 0.95 + level * 0.05  # follow slow daylight changes
            time.sleep(0.3)
    finally:
        GPIO.cleanup()
        camera.release()


if __name__ == "__main__":
    main()
