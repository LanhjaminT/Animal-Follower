#!/usr/bin/env python3
"""animal_lib.py - the 'brain' of the animal-following robot.  Two parts, no ROS in here:

  AnimalDetector : loads your trained YOLO model (best.pt) and turns a camera picture into a list of
                   detections  [Det(name, conf, x1, y1, x2, y2), ...].
  FollowLogic    : the decision maker.  Every camera frame you give it the detections and it answers
                   (forward, turn, state).  VIEW and TRACK modes live here.

Conventions (same as motor_node.py):   forward = linear.x (-1..1)    turn = angular.z (+ = LEFT)
err = how far the animal is from the picture centre:  -1 = far left edge, 0 = centred, +1 = far right edge
size = how much of the picture the animal fills (bigger = closer):  max(box height / H, box width / W)
"""
import os
import re
from dataclasses import dataclass

# --------------------------------------------------------------------------------------
# Every tunable number, with its default.  follow_node.py turns each one into a ROS 2
# parameter, so you can change it LIVE:   ros2 param set /follow_node stop_size 0.6
# --------------------------------------------------------------------------------------
DEFAULTS = {
    # detector
    "conf": 0.35,            # ignore detections below this confidence
    "imgsz": 640,            # YOLO input size (smaller = faster, bigger = sees small animals)
    "min_box": 0.06,         # ignore boxes smaller than this fraction of the picture (far/noise)
    "confirm_frames": 5,     # animal must be seen this many frames before the robot reacts
    "camera_width": 480,     # asks camera_node to publish this width (0 = leave camera alone)
    # searching (spin a little, stop, look)
    "search_spin": 0.125,     # seconds of spinning
    "search_pause": 0.50,    # seconds standing still to look
    "search_turn": 1.0,      # angular.z while searching
    "search_dir": 1.0,       # +1 = spin left, -1 = spin right
    # centring on the animal (both modes)
    "center_tol": 0.18,      # animal within +/- this of the centre counts as 'centred'
    "aim_turn": 0.7,         # angular.z while aiming (motors need ~0.67 to move at all)
    "aim_on": 0.10,          # seconds of each aiming nudge
    "aim_off": 0.30,         # seconds to wait after a nudge so the camera can settle
    # driving to the animal (TRACK only)
    "forward": 0.75,         # linear.x while driving (0.67 is about the slowest the motors do)
    "drive_tol": 0.35,       # animal further off-centre than this -> stop driving, aim first
    "steer_gain": 0.6,       # how hard to steer toward the animal while driving
    "steer_max": 0.35,       # biggest steering turn while driving
    "stop_size": 0.75,       # TRACK: stop when the animal fills this much of the picture
    "resume_gap": 0.08,      # drive again if it shrinks below stop_size - resume_gap
    # losing the animal
    "lost_grace": 0.6,       # seconds to stand still when it disappears
    "recover_time": 2.5,     # then seconds spent turning toward where it was last seen
    "near_hold": 3.0,        # TRACK: if it vanished while very close, wait this long before searching
}


@dataclass
class Det:
    name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self):
        return 0.5 * (self.x1 + self.x2)

    @property
    def w(self):
        return self.x2 - self.x1

    @property
    def h(self):
        return self.y2 - self.y1

    @property
    def area(self):
        return self.w * self.h


# ======================================================================================
# Detector
# ======================================================================================
class AnimalDetector:
    """Usage:  det = AnimalDetector('best.pt');  dets = det.detect(bgr_image)
    Also accepts a TensorRT engine made by export_trt.py (e.g. 'best_320.engine'). An engine has a FIXED
    input size, which is read from the file name (_320), so the live 'imgsz' parameter is ignored for it."""

    def __init__(self, path, imgsz=640, conf=0.35):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        self.engine_imgsz = None
        if str(path).lower().endswith(".engine"):
            m = re.search(r"_(\d+)\.engine$", str(path).lower())
            self.engine_imgsz = int(m.group(1)) if m else 640
        os.environ.setdefault("YOLO_VERBOSE", "False")
        from ultralytics import YOLO            # ImportError here = wrong Python environment
        import numpy as np
        self.model = YOLO(path)
        self.names = dict(self.model.names)     # {0: 'bird', 1: 'bobcat', ...}
        self.device, self.half = "cpu", False
        try:
            import torch
            if torch.cuda.is_available():
                self.device, self.half = 0, True
        except ImportError:
            pass
        blank = np.zeros((240, 320, 3), np.uint8)
        self.detect(blank, conf=conf, imgsz=imgsz)      # warm-up: first run is slow
        self.info = "%s on %s" % (os.path.basename(path), "GPU" if self.device == 0 else "CPU")
        if self.engine_imgsz:
            self.info = "%s (TensorRT engine, fixed input %d)" % (os.path.basename(path), self.engine_imgsz)

    def detect(self, bgr, conf=0.35, imgsz=640):
        if self.engine_imgsz:                    # TensorRT engine: input size is baked in
            imgsz, half = self.engine_imgsz, False
        else:
            imgsz, half = max(160, int(round(int(imgsz) / 32.0)) * 32), self.half
        r = self.model.predict(bgr, imgsz=imgsz, conf=float(conf), device=self.device,
                               half=half, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        return [Det(str(self.names[int(c)]), float(cf), float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                for b, cf, c in zip(xyxy, confs, cls)]


# ======================================================================================
# Decision maker
# ======================================================================================
class FollowLogic:
    """Call step() once per camera frame.

    States:
      SEARCH      no animal: spin a little, stop, look, repeat
      CONFIRM     something target-like is in view: stand still until it was seen 'confirm_frames' times
      AIM         animal found but off-centre: small nudges toward it (turning only)
      CENTERED    VIEW mode: animal is centred - hold still and keep watching
      DRIVE       TRACK mode: drive toward the animal, steering a little
      ARRIVED     TRACK mode: animal fills 'stop_size' of the picture - stop (keeps centring it)
      LOST-HOLD   it just disappeared: stand still for a moment
      NEAR-HOLD   TRACK: it vanished while very close (too big to detect?) - wait, don't wander off
      RECOVER     turn toward the side where it was last seen
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.hits = 0               # consecutive-ish frames with a candidate (misses count down)
        self.was_locked = False     # have we been following an animal recently?
        self.arrived = False
        self.last_seen = -1e9       # last time ANY candidate was in view
        self.t_track = -1e9         # last time we were actually following one
        self.last_err = 0.0
        self.last_size = 0.0
        self.last_cx = None
        self.last_side = 1.0        # +1 = it was on the left (turn left), -1 = on the right
        self.state = "SEARCH"
        self.phase_t0 = 0.0

    # ---- choose which detection to follow -------------------------------------------------
    def pick(self, dets, W, H, P):
        target = str(P["target"]).lower()
        best, best_score = None, 0.0
        for d in dets:
            if target != "all" and d.name.lower() != target:
                continue
            if max(d.h / float(H), d.w / float(W)) < float(P["min_box"]):
                continue
            score = d.area
            if self.was_locked and self.last_cx is not None and abs(d.cx - self.last_cx) < 0.25 * W:
                score *= 1.5            # stick with the animal we were already following
            if score > best_score:
                best, best_score = d, score
        return best

    # ---- one decision -----------------------------------------------------------------
    def step(self, now, dets, W, H, P):
        "Return (forward, turn, state, info).  info = dict(det, err, size, hits)."
        mode = str(P["mode"]).lower()
        cand = self.pick(dets, W, H, P)
        gap = now - self.last_seen
        self.hits = min(self.hits + 1, 50) if cand is not None else max(0, self.hits - 1)
        tracking = cand is not None and (
            self.hits >= int(P["confirm_frames"]) or (self.was_locked and gap < float(P["lost_grace"])))
        if cand is not None:
            self.last_seen = now

        lin, turn_dir, turn_mag, pulse = 0.0, 0.0, 0.0, None     # pulse = (on_seconds, off_seconds)
        err, size = None, None

        if tracking:
            self.was_locked = True
            self.t_track = now
            err = (cand.cx - W / 2.0) / (W / 2.0)
            size = max(cand.h / float(H), cand.w / float(W))
            self.last_err, self.last_size, self.last_cx = err, size, cand.cx
            if abs(err) > 0.05:
                self.last_side = -1.0 if err > 0 else 1.0
            if mode == "track":
                if size >= float(P["stop_size"]):
                    self.arrived = True
                elif size < float(P["stop_size"]) - float(P["resume_gap"]):
                    self.arrived = False
            else:
                self.arrived = False
            aim = (-1.0 if err > 0 else 1.0, float(P["aim_turn"]), (float(P["aim_on"]), float(P["aim_off"])))
            if mode == "view" or self.arrived:
                if abs(err) <= float(P["center_tol"]):
                    state = "ARRIVED" if mode == "track" else "CENTERED"
                else:
                    state = "AIM"
                    turn_dir, turn_mag, pulse = aim
            elif abs(err) > float(P["drive_tol"]):
                state = "AIM"
                turn_dir, turn_mag, pulse = aim
            else:
                state = "DRIVE"
                lin = float(P["forward"])
                if abs(err) > 0.5 * float(P["center_tol"]):
                    steer = min(float(P["steer_max"]), float(P["steer_gain"]) * abs(err))
                    turn_dir, turn_mag = (-1.0 if err > 0 else 1.0), steer
        elif cand is not None:
            state = "CONFIRM"                         # stand still, wait for it to be confirmed
        else:
            state = "SEARCH"
            if self.was_locked:
                since = now - self.t_track
                near = mode == "track" and self.last_size >= float(P["stop_size"]) - 0.15
                if since < float(P["lost_grace"]):
                    state = "LOST-HOLD"
                elif near:
                    if since < float(P["near_hold"]):
                        state = "NEAR-HOLD"
                    else:
                        self._forget()
                elif since < float(P["lost_grace"]) + float(P["recover_time"]):
                    state = "RECOVER"
                    turn_dir, turn_mag = self.last_side, float(P["search_turn"])
                    pulse = (float(P["search_spin"]), float(P["search_pause"]))
                else:
                    self._forget()
            if state == "SEARCH":
                turn_dir = 1.0 if float(P["search_dir"]) >= 0 else -1.0
                turn_mag = float(P["search_turn"])
                pulse = (float(P["search_spin"]), float(P["search_pause"]))

        if state != self.state:                       # a pulse pattern restarts when the state changes
            self.state = state
            self.phase_t0 = now
        turn = 0.0
        if pulse is not None:
            on, off = pulse
            if ((now - self.phase_t0) % (on + off)) < on:
                turn = turn_dir * turn_mag
        else:
            turn = turn_dir * turn_mag                # steady turn (steering while driving)
        info = {"det": cand, "err": err, "size": size, "hits": self.hits}
        return lin, turn, state, info

    def _forget(self):
        self.was_locked = False
        self.arrived = False
        self.hits = 0
