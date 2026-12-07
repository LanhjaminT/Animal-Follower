#!/usr/bin/env python3
"""ros_lib.py - small ROS 2 helpers (image <-> message conversion, node runner).
Built on the ME/EE 5990 course robot starter code (Dr. Alireza Fath, University of Vermont).

  need_ros()          - import rclpy or print a friendly message and exit
  image_to_msg(img)   - OpenCV/NumPy BGR image -> sensor_msgs/msg/Image  (no cv_bridge needed)
  msg_to_image(msg)   - sensor_msgs/msg/Image -> NumPy BGR image
  run_nodes(nodes, loop) - spin one or more nodes until Ctrl+C / X / SSH hang-up, then clean up
"""
import os
import sys
import array

import numpy as np


def need_ros():
    try:
        import rclpy  # noqa: F401
        return True
    except ImportError:
        print("ROS 2 (rclpy) not found for this Python.")
        print("  1) Is ROS 2 installed?  ls /opt/ros     (empty -> install ROS 2 first, see README)")
        print("  2) Always start programs with ./run.sh <program>.py (it loads ROS 2 for you).")
        sys.exit(1)


def init():
    """rclpy.init() without ROS's own Ctrl+C handler: Ctrl+C becomes a normal KeyboardInterrupt,
    so our clean-up code (send 'stop', close camera) still runs while ROS is alive."""
    import rclpy
    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):
        rclpy.init()


def declare(node, name, value):
    """declare_parameter that accepts 5 as well as 5.0 from 'ros2 param set'
    (dynamic typing), so students do not hit 'wrong parameter type' errors."""
    from rcl_interfaces.msg import ParameterDescriptor
    return node.declare_parameter(name, value, ParameterDescriptor(dynamic_typing=True))


def numbers_only(node, names):
    "Refuse 'ros2 param set' values that are not numbers for these parameters (keeps nodes from crashing)."
    from rcl_interfaces.msg import SetParametersResult

    def check(params):
        for p in params:
            if p.name in names and (isinstance(p.value, bool) or not isinstance(p.value, (int, float))):
                return SetParametersResult(successful=False, reason="%s must be a number" % p.name)
        return SetParametersResult(successful=True)
    node.add_on_set_parameters_callback(check)


def stamp(node, msg_header, frame_id="camera"):
    msg_header.stamp = node.get_clock().now().to_msg()
    msg_header.frame_id = frame_id


def image_to_msg(img, node=None):
    from sensor_msgs.msg import Image
    img = np.ascontiguousarray(img, dtype=np.uint8)
    msg = Image()
    if node is not None:
        stamp(node, msg.header)
    msg.height, msg.width = int(img.shape[0]), int(img.shape[1])
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = int(img.shape[1] * 3)
    try:
        msg.data = array.array("B", img.tobytes())      # fast path (Humble and Jazzy)
    except Exception:
        msg.data = img.tobytes()
    return msg


def msg_to_image(msg):
    try:
        buf = np.frombuffer(msg.data, np.uint8)          # array.array or bytes
    except TypeError:
        buf = np.array(msg.data, np.uint8)               # plain list (rare)
    if msg.encoding in ("bgr8", "rgb8"):
        img = buf.reshape(msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        if msg.encoding == "rgb8":
            img = img[:, :, ::-1]
        return np.ascontiguousarray(img)
    if msg.encoding in ("mono8", "8UC1"):
        g = buf.reshape(msg.height, msg.step)[:, :msg.width]
        return np.ascontiguousarray(np.repeat(g[:, :, None], 3, axis=2))
    raise ValueError("unsupported image encoding: %s" % msg.encoding)


def sensor_qos(depth=1):
    "Best-effort, keep only the newest 'depth' messages - the usual choice for camera images."
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
    return QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST,
                      depth=depth, durability=DurabilityPolicy.VOLATILE)


def run_nodes(nodes, loop=None, period=0.02):
    """Spin the nodes. If 'loop' is given it is called every 'period' seconds (keys, printing).
    Stops on Ctrl+C, SystemExit (X key, SSH hang-up) or ROS shutdown. Always destroys the nodes."""
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    try:
        from rclpy.executors import ExternalShutdownException
    except ImportError:          # very old rclpy
        class ExternalShutdownException(Exception):
            pass
    ex = SingleThreadedExecutor()
    for n in nodes:
        ex.add_node(n)
    try:
        while rclpy.ok():
            ex.spin_once(timeout_sec=period)
            if loop is not None:
                loop()
    except (KeyboardInterrupt, SystemExit, ExternalShutdownException):
        pass
    finally:
        for n in nodes:
            try:
                if hasattr(n, "on_shutdown"):
                    n.on_shutdown()
            except Exception as e:
                print("cleanup warning: %s" % e)
        for n in nodes:
            try:
                ex.remove_node(n)
                n.destroy_node()
            except Exception:
                pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


def here(*parts):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), *parts)

