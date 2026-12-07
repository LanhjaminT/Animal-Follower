#!/usr/bin/env python3
"""check_ros.py - is ROS 2 ready on this robot?  (no wheel motion unless asked)

  ./run.sh check_ros.py            ROS 2 + Python + camera + a tiny publish/subscribe test
  ./run.sh check_ros.py --motors   same, then a short wheel test (WHEELS OFF THE GROUND)
"""
import os
import sys
import time
import argparse

import numpy as np
import cv2

import config as C
import robot_lib as R

results = []


def report(name, ok, detail=""):
    results.append((name, ok))
    print("  [%s] %-20s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def pubsub_test():
    "Create two nodes in this program: one publishes, one subscribes. Did the message arrive?"
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
    import ros_lib as R2
    R2.init()
    got = []
    a, b = Node("check_talker"), Node("check_listener")
    pub = a.create_publisher(String, "/ros_check", 10)
    b.create_subscription(String, "/ros_check", lambda m: got.append(m.data), 10)
    from rclpy.executors import SingleThreadedExecutor
    ex = SingleThreadedExecutor()
    ex.add_node(a)
    ex.add_node(b)
    t_end = time.monotonic() + 5.0
    try:
        while not got and time.monotonic() < t_end:
            pub.publish(String(data="hello robot"))
            ex.spin_once(timeout_sec=0.1)
    finally:
        a.destroy_node()
        b.destroy_node()
        rclpy.shutdown()
    return got[0] if got else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motors", action="store_true", help="short wheel test (wheels off the ground)")
    args = ap.parse_args()
    R.stop_on_signals()
    print("\n=== ROS 2 robot check ===")
    info = R.jetson_info()
    print("  JetPack %s (L4T %s), Ubuntu %s, power mode %s" % (info["jetpack"], info["l4t"], info["ubuntu"], info["power_mode"]))
    print("  Python %s at %s" % (sys.version.split()[0], sys.executable))
    expect = {"22.04": "humble", "24.04": "jazzy"}.get(info["ubuntu"])
    distro = os.environ.get("ROS_DISTRO", "")
    report("ROS 2 installed", bool(distro), (distro or "not found in /opt/ros - install ROS 2 (see README)") +
           ("" if not expect or distro in ("", expect) else "  (expected %s for Ubuntu %s)" % (expect, info["ubuntu"])))
    try:
        import rclpy  # noqa: F401
        report("rclpy (ROS Python)", True, "imports OK")
        ok_rclpy = True
    except Exception as e:
        report("rclpy (ROS Python)", False, "%s - start programs with ./run.sh" % e)
        ok_rclpy = False
    report("OpenCV", True, cv2.__version__)
    report("NumPy", True, np.__version__)
    try:
        import Jetson.GPIO as GPIO
        report("Jetson.GPIO", True, getattr(GPIO, "VERSION", "ok"))
    except Exception as e:
        report("Jetson.GPIO", False, str(e))
    if ok_rclpy:
        try:
            m = pubsub_test()
            report("ROS 2 pub/sub", m is not None, "received '%s' on /ros_check" % m if m else "no message in 5 s")
        except Exception as e:
            report("ROS 2 pub/sub", False, str(e))
    try:
        with R.Camera() as cam:
            frame = cam.read()
            time.sleep(1.5)
            report("Camera", frame is not None, "%s, %.1f FPS" % (cam.backend, cam.fps))
    except Exception as e:
        report("Camera", False, str(e))
    if args.motors:
        if sys.stdin.isatty():
            input("\n  Wheels OFF the ground and motor battery connected? Press Enter to start... ")
        with R.Robot() as bot:
            for name, l, r in [("left wheel forward", 60, 0), ("right wheel forward", 0, 60),
                               ("both forward", 60, 60), ("both backward", -60, -60)]:
                print("  motors: %s" % name, flush=True)
                bot.drive_for(l, r, 1.0)
                time.sleep(0.5)
        report("Motors", True, "did each wheel move as printed?")
    bad = [n for n, ok in results if not ok]
    print("\n  RESULT: %s\n" % ("ALL PASS - robot is ready" if not bad else "FIX: " + ", ".join(bad)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
