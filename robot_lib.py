#!/usr/bin/env python3
"""robot_lib.py - hardware helper library for the robot (motors, camera, live view).
Built on the ME/EE 5990 course robot starter code (Dr. Alireza Fath, University of Vermont).

Building blocks:
  Robot      - drives the two motors (100 Hz software PWM in a background thread) with a
               safety timer: if nobody refreshes the command, the motors stop by themselves.
  Camera     - one class for both cameras: CSI ribbon camera or USB Logitech webcam.
               Always gives you the NEWEST frame as a BGR image of size FRAME_W x FRAME_H.
  LiveView   - shows a picture (plus text) in your laptop browser at http://192.168.50.1:8080
  KeyReader  - reads single key presses in the SSH terminal (no Enter needed).
  helpers    - draw_text, give_to_user, jetson_info, stop_on_signals, video_devices.
"""
import os
import sys
import re
import glob
import time
import json
import select
import signal
import threading
import subprocess

import numpy as np
import cv2

import config as C

# ---------------- motor pins (BOARD numbering) - same wiring as the teleop lab ----------------
ENA, IN1, IN2 = 29, 31, 37      # left motor  (L298N channel A)
ENB, IN3, IN4 = 32, 15, 33      # right motor (L298N channel B)
PINS = [ENA, IN1, IN2, ENB, IN3, IN4]
PWM_HZ = 100                    # one PWM cycle = 10 ms


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _sign(v):
    return 1 if v > 0 else (-1 if v < 0 else 0)


def stop_on_signals():
    """If the SSH window closes (SIGHUP) or the program is killed (SIGTERM),
    raise SystemExit so every 'finally:' / 'with' block runs and the motors stop."""
    def _quit(signum, frame):
        raise SystemExit
    for s in (signal.SIGHUP, signal.SIGTERM):
        try:
            signal.signal(s, _quit)
        except Exception:
            pass


def give_to_user(path):
    """Programs run with sudo, so new files belong to 'root'. This hands a file or folder
    back to your normal user so you can open, edit or delete it in JupyterLab."""
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if uid is None or gid is None or not os.path.exists(path):
        return
    uid, gid = int(uid), int(gid)
    try:
        os.chown(path, uid, gid)
        if os.path.isdir(path):
            for root, dirs, files in os.walk(path):
                for n in dirs + files:
                    os.chown(os.path.join(root, n), uid, gid)
    except OSError:
        pass


# =====================================================================================
# Robot: two motors, background software PWM, safety timer
# =====================================================================================
class Robot:
    """Usage:
        with Robot() as bot:
            bot.set_motors(60, 60, hold=0.5)   # left %, right %; stops after 0.5 s unless refreshed
            bot.drive_for(60, 60, 1.5)         # left %, right %, seconds (blocks, then stops)
    Speeds are -100..100 (%). Positive = forward. Our motors need about 40+ to move."""

    def __init__(self):
        import Jetson.GPIO as GPIO
        self.GPIO = GPIO
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BOARD)
        GPIO.setup(PINS, GPIO.OUT, initial=GPIO.LOW)
        self._lock = threading.Lock()
        self._left = 0.0
        self._right = 0.0
        self._deadline = 0.0
        self._dir = {"L": 0, "R": 0}
        self._running = True
        self._thread = threading.Thread(target=self._pwm_loop, daemon=True)
        self._thread.start()

    # ----- public -----
    def set_motors(self, left, right, hold=0.5):
        "Run the wheels at left/right % until 'hold' seconds pass without a new command."
        left = _clamp(float(left) * C.LEFT_TRIM, -100, 100)
        right = _clamp(float(right) * C.RIGHT_TRIM, -100, 100)
        with self._lock:
            self._left, self._right = left, right
            self._deadline = time.monotonic() + max(0.0, float(hold))

    def drive_for(self, left, right, seconds):
        self.set_motors(left, right, hold=seconds)
        time.sleep(max(0.0, seconds))
        self.stop()

    def forward(self, speed=None, hold=0.5):
        s = C.DRIVE_SPEED if speed is None else speed
        self.set_motors(s, s, hold)

    def stop(self):
        with self._lock:
            self._left = self._right = 0.0
            self._deadline = 0.0

    def close(self):
        self.stop()
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._all_low()
        try:
            self.GPIO.cleanup(PINS)
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ----- internals -----
    def _all_low(self):
        for p in PINS:
            try:
                self.GPIO.output(p, self.GPIO.LOW)
            except Exception:
                pass

    def _set_dir(self, side, d):
        "Set direction pins. Both inputs go LOW first, so IN1/IN2 are never HIGH together."
        if self._dir[side] == d:
            return
        a, b = (IN1, IN2) if side == "L" else (IN3, IN4)
        G = self.GPIO
        G.output(a, G.LOW)
        G.output(b, G.LOW)
        if d > 0:
            G.output(a, G.HIGH)
        elif d < 0:
            G.output(b, G.HIGH)
        self._dir[side] = d

    def _pwm_loop(self):
        G = self.GPIO
        period = 1.0 / PWM_HZ
        try:
            while self._running:
                t0 = time.monotonic()
                with self._lock:
                    if t0 > self._deadline:                  # safety timer
                        self._left = self._right = 0.0
                    left, right = self._left, self._right
                self._set_dir("L", _sign(left))
                self._set_dir("R", _sign(right))
                on_l = abs(left) / 100.0 * period
                on_r = abs(right) / 100.0 * period
                if on_l > 0:
                    G.output(ENA, G.HIGH)
                if on_r > 0:
                    G.output(ENB, G.HIGH)
                for t_off, pin in sorted([(on_l, ENA), (on_r, ENB)]):
                    if t_off <= 0:
                        continue
                    wait = t0 + t_off - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    if t_off < period:
                        G.output(pin, G.LOW)
                rest = t0 + period - time.monotonic()
                if rest > 0:
                    time.sleep(rest)
        finally:
            self._all_low()


# =====================================================================================
# Camera: CSI ribbon camera (GStreamer / Argus) or USB webcam (V4L2)
# =====================================================================================
def video_devices():
    "List of (index, name) for /dev/video* devices, read from /sys."
    out = []
    for p in glob.glob("/sys/class/video4linux/video*"):
        m = re.search(r"(\d+)$", p)
        if not m:
            continue
        try:
            with open(os.path.join(p, "name")) as f:
                name = f.read().strip()
        except OSError:
            name = "?"
        out.append((int(m.group(1)), name))
    return sorted(out)


def csi_present():
    "CSI cameras show up as 'vi-output, imx219 ...' (or similar)."
    return any("vi-output" in n.lower() for _, n in video_devices())


def opencv_has_gstreamer():
    try:
        return re.search(r"GStreamer:\s+YES", cv2.getBuildInformation()) is not None
    except Exception:
        return False


def _die_with_parent():
    "Child process (gst-launch) is killed if our Python program dies."
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG = 1
    except Exception:
        pass


CSI_MODES = [(1640, 1232, 30), (1280, 720, 60), (1920, 1080, 30)]   # full view first


def _csi_pipeline(w, h, fps, sink):
    flip = 2 if C.FLIP == 2 else 0
    return ("nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM),width=%d,height=%d,framerate=%d/1 ! "
            "nvvidconv flip-method=%d ! video/x-raw,width=%d,height=%d,format=BGRx ! "
            "videoconvert ! video/x-raw,format=BGR ! %s" % (w, h, fps, flip, C.FRAME_W, C.FRAME_H, sink))


class Camera:
    """Usage:
        with Camera() as cam:
            frame = cam.read()        # newest frame, BGR, FRAME_H x FRAME_W x 3 (uint8)
    cam.backend tells you which path worked: csi-opencv, csi-gst-pipe or usb-v4l2:/dev/videoN."""

    def __init__(self):
        self.backend = None
        self.fps = 0.0
        self._cap = None
        self._proc = None
        self._frame = None
        self._count = 0
        self._cond = threading.Condition()
        self._running = True
        self._flip_in_software = False
        errors = []
        want = str(C.CAMERA).lower()
        if want in ("auto", "csi") and (want == "csi" or csi_present()):
            for w, h, fps in CSI_MODES:
                if self._try_csi_opencv(w, h, fps) or self._try_csi_pipe(w, h, fps):
                    break
            if self.backend is None:
                errors.append("CSI camera did not start (reseat the ribbon, then: sudo systemctl restart nvargus-daemon)")
        if self.backend is None and want in ("auto", "usb"):
            if not self._try_usb():
                errors.append("no USB webcam frames (replug the C270, check: ls /dev/video*)")
        if self.backend is None:
            raise RuntimeError("camera not found: " + "; ".join(errors or ["check CAMERA in config.py"]))
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()
        self.read(timeout=5.0)

    # ----- backends -----
    def _try_csi_opencv(self, w, h, fps):
        if not opencv_has_gstreamer():
            return False
        cap = cv2.VideoCapture(_csi_pipeline(w, h, fps, "appsink drop=true max-buffers=1"), cv2.CAP_GSTREAMER)
        ok = cap.isOpened() and cap.read()[0]
        if not ok:
            cap.release()
            return False
        self._cap, self.backend = cap, "csi-opencv"
        return True

    def _try_csi_pipe(self, w, h, fps):
        exe = "gst-launch-1.0"
        if not any(os.access(os.path.join(p, exe), os.X_OK) for p in os.environ.get("PATH", "").split(os.pathsep)):
            return False
        cmd = [exe, "-q"] + _csi_pipeline(w, h, fps, "fdsink fd=1 sync=false").split(" ")
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    bufsize=0, preexec_fn=_die_with_parent)
        except OSError:
            return False
        size = C.FRAME_W * C.FRAME_H * 3
        r, _, _ = select.select([proc.stdout], [], [], 4.0)
        if not r:
            proc.kill()
            proc.wait()
            return False
        buf = self._read_exact(proc.stdout, size)
        if buf is None:
            proc.kill()
            proc.wait()
            return False
        self._proc, self.backend = proc, "csi-gst-pipe"
        self._frame = np.frombuffer(buf, np.uint8).reshape(C.FRAME_H, C.FRAME_W, 3).copy()
        return True

    def _try_usb(self):
        if C.USB_DEVICE is not None:
            idx = [int(C.USB_DEVICE)]
        else:
            idx = [i for i, n in video_devices() if "vi-output" not in n.lower()] or [0]
        for i in idx:
            cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok = False
            for _ in range(10):
                if cap.read()[0]:
                    ok = True
                    break
                time.sleep(0.1)
            if ok:
                self._cap, self.backend = cap, "usb-v4l2:/dev/video%d" % i
                self._flip_in_software = True
                return True
            cap.release()
        return False

    @staticmethod
    def _read_exact(f, n):
        chunks, got = [], 0
        while got < n:
            b = f.read(n - got)
            if not b:
                return None
            chunks.append(b)
            got += len(b)
        return b"".join(chunks)

    # ----- grabbing -----
    def _grab_loop(self):
        t_last, n = time.monotonic(), 0
        size = C.FRAME_W * C.FRAME_H * 3
        while self._running:
            if self._proc is not None:
                buf = self._read_exact(self._proc.stdout, size)
                if buf is None:
                    break
                img = np.frombuffer(buf, np.uint8).reshape(C.FRAME_H, C.FRAME_W, 3).copy()
            else:
                ok, img = self._cap.read()
                if not ok or img is None:
                    time.sleep(0.01)
                    continue
                if img.shape[1] != C.FRAME_W or img.shape[0] != C.FRAME_H:
                    img = cv2.resize(img, (C.FRAME_W, C.FRAME_H), interpolation=cv2.INTER_AREA)
                if self._flip_in_software and C.FLIP == 2:
                    img = cv2.rotate(img, cv2.ROTATE_180)
            with self._cond:
                self._frame = img
                self._count += 1
                self._cond.notify_all()
            n += 1
            now = time.monotonic()
            if now - t_last >= 1.0:
                self.fps = n / (now - t_last)
                t_last, n = now, 0

    def read(self, timeout=2.0):
        "Newest frame (a copy). Raises RuntimeError if no frame arrives within 'timeout' s."
        t_end = time.monotonic() + timeout
        with self._cond:
            while self._frame is None:
                left = t_end - time.monotonic()
                if left <= 0:
                    raise RuntimeError("camera gave no frames (is another program using it?)")
                self._cond.wait(left)
            return self._frame.copy()

    @property
    def frame_count(self):
        return self._count

    def close(self):
        self._running = False
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=2)
                except Exception:
                    pass
        if self._cap is not None:
            if hasattr(self, "_thread"):
                self._thread.join(timeout=1.0)
            self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# =====================================================================================
# LiveView: picture in your laptop browser (MJPEG stream)
# =====================================================================================
class LiveView:
    """Usage: view = LiveView(); view.update(frame, ['state: TRACK']); ... view.close()
    Then open http://192.168.50.1:8080 on your laptop (same network as the robot)."""

    def __init__(self, port=None, max_fps=10):
        from http.server import BaseHTTPRequestHandler
        try:
            from http.server import ThreadingHTTPServer
        except ImportError:   # very old Python
            from http.server import HTTPServer as ThreadingHTTPServer
        self.port = port or C.LIVE_VIEW_PORT
        self._jpg = None
        self._cond = threading.Condition()
        self._min_dt = 1.0 / max_fps
        self._t_last = 0.0
        self._server = None
        view = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.startswith("/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    try:
                        while view._server is not None:
                            with view._cond:
                                view._cond.wait(1.0)
                                jpg = view._jpg
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                else:
                    page = (b"<html><head><title>ME 5990 live view</title></head>"
                            b"<body style='background:#153657;color:white;font-family:Arial'>"
                            b"<h3>Animal Follower - live view</h3>"
                            b"<img src='/stream' style='width:640px;image-rendering:pixelated'></body></html>")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(page)))
                    self.end_headers()
                    self.wfile.write(page)

        try:
            srv = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
            srv.daemon_threads = True
            self._server = srv
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            print("Live view: http://192.168.50.1:%d" % self.port, flush=True)
        except OSError as e:
            print("Live view off (port %d busy? %s). Everything else still works." % (self.port, e), flush=True)

    def update(self, frame, lines=()):
        if self._server is None:
            return
        now = time.monotonic()
        if now - self._t_last < self._min_dt:
            return
        self._t_last = now
        img = frame.copy()
        if img.shape[1] < 320:
            img = cv2.resize(img, (320, int(320 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_NEAREST)
        draw_text(img, lines)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok:
            with self._cond:
                self._jpg = buf.tobytes()
                self._cond.notify_all()

    def close(self):
        srv, self._server = self._server, None
        if srv is not None:
            with self._cond:
                self._cond.notify_all()
            srv.shutdown()
            srv.server_close()


def draw_text(img, lines, color=(255, 255, 255)):
    "Write text lines in the top-left corner with a dark background box."
    y = 18
    for s in lines:
        if not s:
            continue
        (tw, th), _ = cv2.getTextSize(str(s), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (2, y - th - 4), (8 + tw, y + 4), (0, 0, 0), -1)
        cv2.putText(img, str(s), (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        y += th + 10
    return img


# =====================================================================================
# KeyReader: single key presses from the SSH terminal
# =====================================================================================
class KeyReader:
    """with KeyReader() as keys:  for ch in keys.get(): ...
    keys.ok is False if there is no terminal (for example when started from Jupyter)."""

    def __init__(self):
        self.ok = sys.stdin.isatty()
        self._old = None

    def __enter__(self):
        if self.ok:
            import termios
            import tty
            fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(fd)
            tty.setcbreak(fd)          # keys arrive one by one; Ctrl+C still works
        return self

    def get(self):
        if not self.ok:
            return ""
        out = ""
        fd = sys.stdin.fileno()
        while select.select([fd], [], [], 0)[0]:
            try:
                b = os.read(fd, 64)
            except OSError:
                break
            if not b:
                raise SystemExit      # terminal closed (SSH hang-up)
            out += b.decode("utf-8", "ignore")
        return out.lower()

    def __exit__(self, *exc):
        if self._old is not None:
            import termios
            try:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old)
            except Exception:
                pass
        return False


# =====================================================================================
# Jetson information
# =====================================================================================
def jetson_info():
    info = {"l4t": "unknown", "jetpack": "unknown", "power_mode": "unknown", "ubuntu": "unknown"}
    try:
        with open("/etc/nv_tegra_release") as f:
            m = re.search(r"R(\d+).*?REVISION:\s*([\d.]+)", f.read())
        if m:
            major = int(m.group(1))
            info["l4t"] = "R%d.%s" % (major, m.group(2))
            info["jetpack"] = "6.x" if major == 36 else ("7.x" if major >= 38 else "older/other")
    except OSError:
        pass
    try:
        with open("/etc/os-release") as f:
            m = re.search(r'VERSION_ID="?([\d.]+)', f.read())
        if m:
            info["ubuntu"] = m.group(1)
    except OSError:
        pass
    try:
        out = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"NV Power Mode:\s*(\S+)", out)
        if m:
            info["power_mode"] = m.group(1)
    except Exception:
        pass
    return info


if __name__ == "__main__":
    print(json.dumps(jetson_info(), indent=2))
    print("This is a library. Run ./run.sh check_ros.py instead.")
