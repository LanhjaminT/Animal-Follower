#!/usr/bin/env python3
"""follow_node.py - robot follows animals with your YOLO model (best.pt) as a ROS 2 node.
Terminal 1: ./run.sh bringup.py        Terminal 2: ./run.sh follow_node.py

  Modes   VIEW  : spin (short spins + pauses) until an animal is spotted, then keep it centred by turning only.
          TRACK : same search, then drive up to the animal and stop when it fills 'stop_size' of the picture.
  Target  ALL animals, or ONE species (bird bobcat cat coyote dog opossum rabbit raccoon skunk squirrel).
  Start-up menu asks for mode + target.  Skip it:   ./run.sh follow_node.py --mode track --target dog

  Keys:  G = go   SPACE = pause   M = switch VIEW/TRACK   T = next target (all, bird, bobcat, ...)   X = quit
  Starts PAUSED (it decides, but sends 'stop').  Same thing from another terminal:
         ros2 param set /follow_node enabled true
  Subscribes /image_raw    Publishes /cmd_vel (to motor_node), /follow_state (text)
  Annotated live view (boxes, state): http://192.168.50.1:8081      (bringup's own view stays on :8080)
  Change ANY setting live, e.g.:  ros2 param set /follow_node stop_size 0.6      (list: ros2 param list /follow_node)
Every decision is written to follow_log.csv.
"""
import argparse
import os
import sys
import time

import cv2

import ros_lib as R2
R2.need_ros()
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rcl_interfaces.msg import SetParametersResult, ParameterValue, ParameterType
from rcl_interfaces.msg import Parameter as ParamMsg
from rcl_interfaces.srv import SetParameters
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from std_msgs.msg import String

import robot_lib as R
import animal_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))

RANGES = {                      # (min, max) accepted by 'ros2 param set'
    "conf": (0.05, 0.95), "imgsz": (160, 1280), "min_box": (0.0, 0.9), "confirm_frames": (1, 30),
    "camera_width": (0, 320), "search_spin": (0.05, 2.0), "search_pause": (0.05, 3.0),
    "search_turn": (0.0, 1.5), "search_dir": (-1.0, 1.0), "center_tol": (0.02, 1.0), "aim_turn": (0.0, 1.5),
    "aim_on": (0.02, 1.0), "aim_off": (0.05, 3.0), "forward": (0.0, 1.5), "drive_tol": (0.05, 1.0),
    "steer_gain": (0.0, 3.0), "steer_max": (0.0, 1.0), "stop_size": (0.2, 1.0), "resume_gap": (0.0, 0.5),
    "lost_grace": (0.0, 5.0), "recover_time": (0.0, 20.0), "near_hold": (0.0, 20.0),
}


class FollowNode(Node):
    def __init__(self, detector, mode, target, view):
        super().__init__("follow_node")
        self.det = detector
        self.view = view
        self.logic = L.FollowLogic()
        self.names = []                                   # class names in model order, lower case
        for i in sorted(detector.names):
            n = str(detector.names[i]).lower()
            if n not in self.names:
                self.names.append(n)
        R2.declare(self, "mode", mode)                    # "view" or "track"
        R2.declare(self, "target", target)                # "all" or one class name
        for k, v in L.DEFAULTS.items():
            R2.declare(self, k, float(v))
        self.declare_parameter("enabled", False)          # False = PAUSED (decides, but sends 'stop')
        R2.numbers_only(self, tuple(L.DEFAULTS))
        self.add_on_set_parameters_callback(self._check_params)
        self.create_subscription(Image, "/image_raw", self.on_image, R2.sensor_qos(1))
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.state_pub = self.create_publisher(String, "/follow_state", 10)
        # ask camera_node for a bigger picture (animals are small in a 160 px image)
        self.cam_cli = self.create_client(SetParameters, "/camera_node/set_parameters")
        self.cam_timer = self.create_timer(1.0, self._set_camera_width)
        self.n = 0
        self.status = ""
        self.fps = 0.0
        self.t_prev = None
        self.t0 = time.monotonic()
        self.log_path = os.path.join(HERE, "follow_log.csv")
        self.log = open(self.log_path, "w")
        self.log.write("t_s,state,mode,target,seen,conf,err,size,forward,turn,enabled,fps\n")
        R.give_to_user(self.log_path)

    # ---------------- parameters ----------------
    def prm(self, name):
        "Read a parameter. Numbers always come back as float."
        v = self.get_parameter(name).value
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v

    def _check_params(self, params):
        for p in params:
            if p.name == "mode" and str(p.value).lower() not in ("view", "track"):
                return SetParametersResult(successful=False, reason="mode must be view or track")
            if p.name == "target" and (not isinstance(p.value, str) or p.value.lower() not in ["all"] + self.names):
                return SetParametersResult(successful=False,
                                           reason="target must be all or one of: " + " ".join(self.names))
            if p.name in RANGES and isinstance(p.value, (int, float)) and not isinstance(p.value, bool):
                lo, hi = RANGES[p.name]
                if not lo <= float(p.value) <= hi:
                    return SetParametersResult(successful=False, reason="%s must be %g..%g" % (p.name, lo, hi))
        return SetParametersResult(successful=True)

    def params(self):
        P = {k: self.prm(k) for k in L.DEFAULTS}
        P["mode"] = str(self.prm("mode")).lower()
        P["target"] = str(self.prm("target")).lower()
        return P

    def set_param(self, name, value):
        kind = Parameter.Type.BOOL if isinstance(value, bool) else Parameter.Type.STRING
        self.set_parameters([Parameter(name, kind, value)])

    def set_enabled(self, on):
        self.set_param("enabled", bool(on))

    def toggle_mode(self):
        self.set_param("mode", "view" if self.prm("mode") == "track" else "track")

    def next_target(self):
        options = ["all"] + self.names
        cur = str(self.prm("target")).lower()
        i = options.index(cur) if cur in options else 0
        self.set_param("target", options[(i + 1) % len(options)])

    def _set_camera_width(self):
        w = int(self.prm("camera_width"))
        if w <= 0:
            self.cam_timer.cancel()
            return
        if not self.cam_cli.service_is_ready():
            return                                         # bringup not up yet - try again in 1 s
        req = SetParameters.Request()
        req.parameters = [ParamMsg(name="width", value=ParameterValue(
            type=ParameterType.PARAMETER_INTEGER, integer_value=w))]
        self.cam_cli.call_async(req)
        self.cam_timer.cancel()
        self.get_logger().info("asked camera_node for a %d px wide picture" % w)

    # ---------------- every camera frame ----------------
    def on_image(self, msg):
        try:
            img = R2.msg_to_image(msg)
            P = self.params()
            H, W = img.shape[:2]
            dets = self.det.detect(img, conf=P["conf"], imgsz=P["imgsz"])
            now = time.monotonic()
            lin, turn, state, info = self.logic.step(now, dets, W, H, P)
            enabled = bool(self.prm("enabled"))
            twist = Twist()
            if enabled:
                twist.linear.x, twist.angular.z = float(lin), float(turn)
            self.cmd_pub.publish(twist)
            self.state_pub.publish(String(data=state))
        except Exception:
            self.cmd_pub.publish(Twist())                  # whatever went wrong: stop the wheels
            raise
        if self.t_prev is not None:
            dt = now - self.t_prev
            if dt > 0:
                self.fps = 0.8 * self.fps + 0.2 / dt if self.fps else 1.0 / dt
        self.t_prev = now
        self.n += 1
        d = info["det"]
        err, size = info["err"], info["size"]
        self.log.write("%.3f,%s,%s,%s,%s,%.2f,%s,%s,%.2f,%.2f,%d,%.1f\n" % (
            now - self.t0, state, P["mode"], P["target"], d.name if d else "", d.conf if d else 0.0,
            "%.2f" % err if err is not None else "", "%.2f" % size if size is not None else "",
            twist.linear.x, twist.angular.z, enabled, self.fps))
        seen = "%s %.2f err %+.2f size %.2f" % (d.name, d.conf, err, size) if (d and err is not None) else \
            ("%s %.2f (confirming)" % (d.name, d.conf) if d else "nothing")
        self.status = "%-5s %-8s | %-10s | seen: %-34s | %2.0f FPS | %s" % (
            P["mode"].upper(), P["target"], state, seen, self.fps, "GO" if enabled else "PAUSED - press G")
        if self.view is not None:
            self.view.update(self.annotate(img, dets, info, state, P, enabled),
                             ["%s / %s / %s" % (P["mode"].upper(), P["target"], state),
                              "DRIVING" if enabled else "PAUSED", "%.0f FPS" % self.fps])

    def annotate(self, img, dets, info, state, P, enabled):
        out = img.copy()
        H, W = out.shape[:2]
        tol = int(P["center_tol"] * W / 2)
        for x in (W // 2 - tol, W // 2 + tol):
            cv2.line(out, (x, 0), (x, H), (120, 120, 120), 1)
        for d in dets:
            cv2.rectangle(out, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (170, 170, 170), 1)
            cv2.putText(out, "%s %.2f" % (d.name, d.conf), (int(d.x1) + 2, int(d.y2) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
        t = info["det"]
        if t is not None:
            col = (0, 220, 0) if info["err"] is not None else (0, 200, 255)     # green = following
            cv2.rectangle(out, (int(t.x1), int(t.y1)), (int(t.x2), int(t.y2)), col, 3)
        return out

    def on_shutdown(self):
        try:
            self.cmd_pub.publish(Twist())
        finally:
            self.log.close()
            R.give_to_user(self.log_path)
            if self.view is not None:
                self.view.close()


# ============================== start-up menu ==============================
def ask(prompt, valid):
    while True:
        try:
            s = input(prompt).strip().lower()
        except EOFError:
            raise SystemExit
        if s in valid:
            return s
        print("  please type one of: " + ", ".join(sorted(valid)))


def choose_settings(names, mode, target):
    "Return (mode, target). Asks only for what was not given on the command line."
    interactive = sys.stdin.isatty()
    if mode is None:
        if interactive:
            print("\nMODE\n  1) VIEW  - spin until an animal is spotted, then keep it centred (turning only)"
                  "\n  2) TRACK - spin until an animal is spotted, then drive up to it")
            mode = {"1": "view", "2": "track", "view": "view", "track": "track"}[ask(
                "Choose 1 or 2: ", {"1", "2", "view", "track"})]
        else:
            mode = "view"
    if target is None:
        if interactive:
            print("\nWHICH ANIMAL?\n  0) ALL animals")
            for i, n in enumerate(names, 1):
                print("  %d) %s only" % (i, n))
            valid = {str(i) for i in range(len(names) + 1)} | set(names) | {"all"}
            a = ask("Choose 0-%d: " % len(names), valid)
            target = "all" if a in ("0", "all") else (names[int(a) - 1] if a.isdigit() else a)
        else:
            target = "all"
    return mode, target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["view", "track"], help="skip the mode question")
    ap.add_argument("--target", help="'all' or an animal name - skips the animal question")
    ap.add_argument("--model", default=os.path.join(HERE, "best.pt"), help="path to your YOLO weights")
    ap.add_argument("--view-port", type=int, default=8081, help="annotated live view port (0 = off)")
    args = ap.parse_args()

    print("Loading %s ..." % args.model, flush=True)
    try:
        det = L.AnimalDetector(args.model, imgsz=int(L.DEFAULTS["imgsz"]), conf=L.DEFAULTS["conf"])
    except FileNotFoundError:
        print("\nbest.pt not found at %s\nCopy it next to follow_node.py or use  --model /path/to/best.pt" % args.model)
        return
    except ImportError as e:
        print("\nCould not import '%s' in this Python:\n  %s\nrun.sh printed 'Using Python: ...' above - it must be "
              "the environment that has ultralytics + torch (your ~/edgeai)." % (getattr(e, "name", "?"), sys.executable))
        return
    print("Model ready: %s, classes: %s" % (det.info, ", ".join(str(v) for v in det.names.values())))

    names = []
    for i in sorted(det.names):
        n = str(det.names[i]).lower()
        if n not in names:
            names.append(n)
    target = args.target.lower() if args.target else None
    if target is not None and target != "all" and target not in names:
        print("Unknown animal '%s' - pick it from the menu." % target)
        target = None
    mode, target = choose_settings(names, args.mode, target)

    R2.init()
    R.stop_on_signals()
    view = R.LiveView(port=args.view_port) if args.view_port else None
    with R.KeyReader() as keys:
        node = FollowNode(det, mode, target, view)
        print(__doc__)
        print("Start-up settings: mode %s, target %s.  Robot is PAUSED - press G when the animal picture is ready."
              % (mode.upper(), target))
        state = {"t": 0.0}

        def loop():
            for ch in keys.get():
                if ch == "g":
                    node.set_enabled(True)
                elif ch == " ":
                    node.set_enabled(False)
                elif ch == "m":
                    node.toggle_mode()
                elif ch == "t":
                    node.next_target()
                elif ch == "x":
                    raise SystemExit
            now = time.monotonic()
            if now - state["t"] > 0.2:
                state["t"] = now
                if node.n == 0:
                    print("\r  waiting for /image_raw ... is bringup.py running in Terminal 1?", end="", flush=True)
                else:
                    print("\r  " + node.status + "   ", end="", flush=True)
        R2.run_nodes([node], loop=loop, period=0.02)
    print("\nfollow stopped. Log: follow_log.csv")


if __name__ == "__main__":
    main()
