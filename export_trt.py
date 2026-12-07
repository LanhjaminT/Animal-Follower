#!/usr/bin/env python3
"""export_trt.py - ONE-TIME: turn best.pt into a TensorRT FP16 engine for the Jetson's GPU.

  python3 export_trt.py                      -> best_320.engine   (input size 320, fits the 320x240 camera)
  python3 export_trt.py --imgsz 480          -> best_480.engine
  Run it in your normal (NOT sudo) terminal with the edgeai environment active:  source ~/edgeai/bin/activate
  It takes a few minutes. Build the engine ON the Jetson (an engine only works on the GPU/TensorRT it was made with).
  Then:   ./run.sh follow_node.py --model best_320.engine
"""
import argparse
import os
import shutil

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="best.pt")
ap.add_argument("--imgsz", type=int, default=320, help="square input size (multiple of 32)")
args = ap.parse_args()

from ultralytics import YOLO

out = YOLO(args.model).export(format="engine", half=True, imgsz=args.imgsz, device=0, batch=1)
dst = os.path.splitext(args.model)[0] + "_%d.engine" % args.imgsz
shutil.move(str(out), dst)
print("\nDone: %s\nRun:  ./run.sh follow_node.py --model %s" % (dst, dst))
