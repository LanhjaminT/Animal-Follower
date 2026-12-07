#!/usr/bin/env python3
"""
animal_tracker.py - live animal detection + tracking on a Jetson Orin Nano.

Reads frames from a USB webcam (Logitech, V4L2), runs your trained Ultralytics
YOLO model on the GPU, tracks each animal with ByteTrack so it keeps one ID
from frame to frame, and shows the result in a web browser (the Jetson is
headless, so there is no desktop window).

Works with:
  * detection models  (boxes + species + confidence)  -> tracked with IDs
  * classification models (one species label per frame) -> smoothed over time

Quick start (on the Jetson):
    python3 animal_tracker.py --weights best.pt
    # then open  http://<jetson-ip>:8000  in a browser on the same network

Useful options:
    --source 0              webcam index (default 0 = /dev/video0), or a video file
    --weights best.engine   a TensorRT-exported model (fastest)
    --conf 0.4              minimum confidence
    --save-dir captures     save a snapshot + CSV log row for every NEW animal
    --no-stream             run without the web page (logging only)
Press Ctrl+C to stop.
"""

from __future__ import annotations

import argparse
import csv
import http.server
import socketserver
import threading
import time
import zlib
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# 1. Camera
# --------------------------------------------------------------------------- #
class Camera:
    """Reads the webcam in a background thread and always keeps the LATEST frame.

    Why a thread? If the model is slower than the camera, frames pile up in the
    driver's buffer and the picture you see lags further and further behind
    real life. Reading continuously and keeping only the newest frame avoids that.
    """

    def __init__(self, source=0, width=1280, height=720, fps=30):
        self.is_file = isinstance(source, str) and not source.isdigit()
        src = source if self.is_file else int(source)

        # CAP_V4L2 = the Linux webcam driver. Much more reliable on Jetson than
        # letting OpenCV guess.
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if not self.is_file else cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera/source {source!r}. "
                "Check `ls /dev/video*` and that no other program is using the webcam."
            )

        if not self.is_file:
            # Ask for MJPG: USB webcams can only do 720p/1080p at 30 fps using
            # MJPG. The default (YUYV) is raw and often drops to 5-10 fps.
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._running = True
        self._finished = False
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                if self.is_file:  # video file ended
                    self._finished = True
                    break
                time.sleep(0.05)  # webcam hiccup, try again
                continue
            with self._lock:
                self._frame = frame
                self._frame_id += 1
            if self.is_file:
                time.sleep(1 / 30)  # play files back at roughly real time

    def read(self, last_id=-1):
        """Return (frame_id, frame). Blocks briefly until a NEW frame arrives."""
        for _ in range(500):
            with self._lock:
                if self._frame is not None and self._frame_id != last_id:
                    return self._frame_id, self._frame.copy()
            if self._finished:
                return None, None
            time.sleep(0.005)
        return None, None

    def release(self):
        self._running = False
        self._thread.join(timeout=1)
        self.cap.release()


# --------------------------------------------------------------------------- #
# 2. Model wrapper
# --------------------------------------------------------------------------- #
class AnimalModel:
    """Wraps an Ultralytics YOLO model (detect or classify) behind one method."""

    def __init__(self, weights, conf=0.4, imgsz=640, device="cuda:0", half=True,
                 task=None, tracker="bytetrack.yaml", smooth=8):
        try:
            from ultralytics import YOLO  # imported here so --help works without it
        except ImportError:
            raise SystemExit(
                "\nThe 'ultralytics' package is not installed in this Python environment.\n"
                "On a Jetson, do NOT just run a plain `pip install ultralytics` (it can replace the\n"
                "GPU build of PyTorch with a CPU-only one). Use:\n"
                "    pip install ultralytics --no-deps\n"
                "    pip install matplotlib pillow pyyaml requests scipy tqdm psutil polars ultralytics-thop\n"
            ) from None

        # task is only needed for exported .engine/.onnx files, which don't
        # remember what kind of model they are. For .pt files it is auto-detected.
        self.model = YOLO(weights, task=task) if task else YOLO(weights)
        self.task = self.model.task  # "detect" or "classify"
        self.names = self.model.names  # {0: "deer", 1: "coyote", ...}
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.tracker = tracker

        # FP16 ("half precision") is ~2x faster on the Jetson GPU. Ultralytics 8.4.80+ renamed
        # the option from half=True to quantize=16 and prints a warning on EVERY frame if you
        # use the old name, so pick whichever name this install understands.
        try:
            import ultralytics
            ver = tuple(int(x) for x in ultralytics.__version__.split(".")[:3])
        except Exception:
            ver = (0, 0, 0)
        if not half:
            self.precision = {}
        elif ver >= (8, 4, 80):
            self.precision = {"quantize": 16}
        else:
            self.precision = {"half": True}
        self._probs = deque(maxlen=smooth)  # classification smoothing window

    def warmup(self, shape=(720, 1280, 3)):
        """The first inference is slow (CUDA setup). Do it once before going live."""
        self.infer(np.zeros(shape, dtype=np.uint8))
        self._probs.clear()

    def infer(self, frame):
        """Return a list of dicts: {id, name, conf, box} (box is None for classifiers)."""
        if self.task == "classify":
            r = self.model.predict(frame, imgsz=self.imgsz, device=self.device,
                                   verbose=False, **self.precision)[0]
            self._probs.append(r.probs.data.cpu().numpy())
            avg = np.mean(self._probs, axis=0)  # smooth so the label doesn't flicker
            k = int(avg.argmax())
            if avg[k] < self.conf:
                return []
            return [{"id": None, "name": self.names[k], "conf": float(avg[k]), "box": None}]

        # Detection: .track() = detect + keep a persistent ID for each animal.
        r = self.model.track(frame, persist=True, tracker=self.tracker, conf=self.conf,
                             imgsz=self.imgsz, device=self.device, verbose=False,
                             **self.precision)[0]
        out = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [None] * len(clss)
            for b, c, k, i in zip(xyxy, confs, clss, ids):
                out.append({"id": None if i is None else int(i), "name": self.names[int(k)],
                            "conf": float(c), "box": tuple(int(v) for v in b)})
        return out


# --------------------------------------------------------------------------- #
# 3. Drawing
# --------------------------------------------------------------------------- #
def _color_for(name):
    """Stable bright colour per species (same species = same colour every frame)."""
    h = zlib.crc32(name.encode()) % 180  # crc32 (unlike hash()) is the same on every run
    bgr = cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw(frame, detections, fps, species_seen, task):
    h, w = frame.shape[:2]
    for d in detections:
        if d["box"] is None:
            continue
        x1, y1, x2, y2 = d["box"]
        col = _color_for(d["name"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        tag = f'{d["name"]} {d["conf"]:.0%}' + (f' #{d["id"]}' if d["id"] is not None else "")
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), col, -1)
        cv2.putText(frame, tag, (x1 + 3, max(th, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 2, cv2.LINE_AA)

    if task == "classify" and detections:  # one big label for classifiers
        d = detections[0]
        cv2.putText(frame, f'{d["name"]}  {d["conf"]:.0%}', (15, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, _color_for(d["name"]), 3, cv2.LINE_AA)

    # HUD (heads-up display) bar
    cv2.rectangle(frame, (0, 0), (w, 40), (0, 0, 0), -1)
    summary = "  ".join(f"{n}:{c}" for n, c in species_seen.most_common(4)) or "none yet"
    cv2.putText(frame, f"FPS {fps:4.1f} | in view: {len(detections)} | seen: {summary}",
                (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


# --------------------------------------------------------------------------- #
# 4. Web streaming (MJPEG) - view the live video from any browser
# --------------------------------------------------------------------------- #
class StreamServer:
    PAGE = (b"<html><body style='margin:0;background:#111;color:#eee;font-family:sans-serif'>"
            b"<h3 style='padding:8px 12px;margin:0'>Jetson animal tracker</h3>"
            b"<img src='/stream.mjpg' style='width:100%;max-width:1280px'></body></html>")

    def __init__(self, port=8000):
        self.port = port
        self._jpeg = None
        self._cond = threading.Condition()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):  # keep the terminal quiet
                pass

            def do_GET(self):
                if self.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(outer.PAGE)
                elif self.path.startswith("/stream.mjpg"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while True:
                            with outer._cond:
                                outer._cond.wait(timeout=2)
                                jpg = outer._jpeg
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                             b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n")
                            self.wfile.write(jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass  # browser tab closed
                else:
                    self.send_error(404)

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._httpd = Server(("0.0.0.0", port), Handler)
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    def push(self, frame, quality=80):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            with self._cond:
                self._jpeg = buf.tobytes()
                self._cond.notify_all()

    def close(self):
        self._httpd.shutdown()


# --------------------------------------------------------------------------- #
# 4b. Track book - confirm real animals and settle on one species per animal
# --------------------------------------------------------------------------- #
class TrackBook:
    """Remembers what each tracked animal has looked like over time.

    Two jobs:
    1. Confirmation: a track ID only counts as a real animal once it has been seen in
       `min_hits` frames. One-frame flickers (a shadow that looks 45% like a coyote) are ignored.
    2. Species vote: the model's guess for ONE animal can flip from frame to frame
       (dog, coyote, dog, ...). Every frame adds its confidence as a vote for that species,
       and the animal is labelled with whichever species has the most votes.
    """

    def __init__(self, min_hits=5):
        self.min_hits = max(1, min_hits)
        self.hits = Counter()
        self.votes = {}
        self.best = {}
        self.confirmed = set()

    def update(self, detections):
        """Feed in this frame's detections. Relabels each tracked detection with its voted
        species and returns the tracks that became confirmed on THIS frame."""
        newly_confirmed = []
        for d in detections:
            i = d["id"]
            if i is None:  # tracker hasn't assigned an ID yet
                continue
            self.hits[i] += 1
            self.votes.setdefault(i, Counter())[d["name"]] += d["conf"]
            self.best[i] = max(self.best.get(i, 0.0), d["conf"])
            d["name"] = self.votes[i].most_common(1)[0][0]
            if i not in self.confirmed and self.hits[i] >= self.min_hits:
                self.confirmed.add(i)
                newly_confirmed.append({"id": i, "name": d["name"], "conf": self.best[i]})
        return newly_confirmed


# --------------------------------------------------------------------------- #
# 5. Event logging - remember each new animal once
# --------------------------------------------------------------------------- #
class EventLogger:
    """Writes one CSV row + one snapshot for every event it is handed
    (a newly CONFIRMED animal, or a changed label for classification models)."""

    def __init__(self, save_dir):
        self.dir = Path(save_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.dir / "detections.csv"
        new = not self.csv_path.exists()
        self._f = open(self.csv_path, "a", newline="")
        self._w = csv.writer(self._f)
        if new:
            self._w.writerow(["timestamp", "track_id", "species", "confidence", "snapshot"])

    def log(self, frame, events):
        for e in events:
            ts = datetime.now()
            tag = e["id"] if e["id"] is not None else "cls"
            snap = self.dir / f'{ts:%Y%m%d_%H%M%S}_{e["name"]}_{tag}.jpg'
            cv2.imwrite(str(snap), frame)
            self._w.writerow([ts.isoformat(timespec="seconds"), e["id"], e["name"],
                              f'{e["conf"]:.3f}', snap.name])
            self._f.flush()
            print(f'[{ts:%H:%M:%S}] NEW {e["name"]} ({e["conf"]:.0%})'
                  + (f' track #{e["id"]}' if e["id"] is not None else ""))

    def close(self):
        self._f.close()


# --------------------------------------------------------------------------- #
# 6. Main loop
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Live animal tracking on a Jetson Orin Nano")
    p.add_argument("--weights", required=True, help="path to your trained model (.pt or .engine)")
    p.add_argument("--source", default="0", help="webcam index (0 = /dev/video0) or a video file")
    p.add_argument("--task", choices=["detect", "classify"], default=None,
                   help="only needed for .engine/.onnx files")
    p.add_argument("--conf", type=float, default=0.4, help="minimum confidence (0-1)")
    p.add_argument("--imgsz", type=int, default=640, help="model input size")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--device", default="cuda:0", help="cuda:0 on the Jetson, cpu to test")
    p.add_argument("--no-half", action="store_true", help="disable FP16 (use for CPU)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-stream", action="store_true", help="don't start the web page")
    p.add_argument("--save-dir", default=None, help="save snapshots + detections.csv here")
    p.add_argument("--min-hits", type=int, default=5,
                   help="frames an animal must be tracked before it is counted/logged (default 5)")
    return p.parse_args()


def run(args):
    # Load the model FIRST. If something is wrong (missing library, wrong path) we stop
    # here, before the camera thread exists, so the program exits cleanly.
    model = AnimalModel(args.weights, conf=args.conf, imgsz=args.imgsz, device=args.device,
                        half=not args.no_half and args.device != "cpu", task=args.task)
    print(f"Model loaded: task={model.task}, classes={list(model.names.values())}")

    cam = Camera(args.source, args.width, args.height, args.fps)
    print(f"Camera opened: {cam.width}x{cam.height}")

    server = logger = None
    species_seen = Counter()   # species -> number of distinct animals seen
    book = TrackBook(args.min_hits)
    fps, last_id, t_prev, last_label = 0.0, -1, time.time(), None

    try:  # everything below is inside try/finally so the camera is ALWAYS released
        model.warmup((cam.height, cam.width, 3))
        server = None if args.no_stream else StreamServer(args.port)
        if server:
            print(f"Live view:  http://<jetson-ip>:{args.port}   (find the IP with: hostname -I)")
        logger = EventLogger(args.save_dir) if args.save_dir else None

        while True:
            last_id, frame = cam.read(last_id)
            if frame is None:
                break

            detections = model.infer(frame)

            if model.task == "classify":  # no IDs, so an "event" is the label changing
                label = detections[0]["name"] if detections else None
                events = []
                if label and label != last_label:
                    events.append({"id": None, "name": label, "conf": detections[0]["conf"]})
                last_label = label
            else:  # detection: events are animals that just became confirmed tracks
                events = book.update(detections)  # also settles each animal's species by vote
            for e in events:
                species_seen[e["name"]] += 1

            now = time.time()
            inst = 1 / max(now - t_prev, 1e-6)             # instantaneous FPS
            fps = 0.9 * fps + 0.1 * inst if fps else inst  # smoothed so the number is readable
            t_prev = now

            frame = draw(frame, detections, fps, species_seen, model.task)
            if logger:
                logger.log(frame, events)
            if server:
                server.push(frame)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        cam.release()
        if server:
            server.close()
        if logger:
            logger.close()
        if species_seen:
            print("Summary (distinct animals seen):", dict(species_seen))


if __name__ == "__main__":
    run(parse_args())
