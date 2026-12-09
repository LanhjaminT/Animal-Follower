# Animal Follower: Live Species Detection and Tracking on a Jetson Orin Nano

**A small robot that finds a chosen animal, turns toward it and drives up to it, using a YOLO11s species detector running entirely on a Jetson Orin Nano.**

![Robot tracking an animal card, as seen by the Jetson](docs/media/Hero-tracking.gif)
*The Jetson's live view while tracking: boxes, confidence, state and FPS.*

Developed by Owen Kilduff, Alex Zaccardi, Kam Drew, Bryce Lublin, and Lanhjamin Tran as the final project for
ME/EE 5990: Edge AI and Robotics, University of Vermont, Fall 2026.
Instructor: Dr. Alireza Fath.

### Team & Contributions

| Member | Main role | Link |
|---|---|---|
| Owen Kilduff | AI Model Developer | TBD |
| Alex Zaccardi | Demo Coordinator | TBD |
| Kam Drew | Technical Developer | TBD |
| Bryce Lublin | Model Tuning Coordinator | TBD |
| Lanhjamin Tran | Code Developer | TBD |

## Table of Contents

1. [Overview & motivation](#1-overview--motivation)
2. [Demo](#2-demo)
3. [System architecture](#3-system-architecture)
4. [Hardware](#4-hardware)
5. [Software & libraries](#5-software--libraries)
6. [Installation](#6-installation)
7. [Usage / how to run](#7-usage--how-to-run)
8. [Technical approach](#8-technical-approach)
9. [Results & evaluation](#9-results--evaluation)
10. [Limitations, ethics & future work](#10-limitations-ethics--future-work)
11. [Repository structure](#11-repository-structure)
12. [Acknowledgments & references](#12-acknowledgments--references)
13. [AI-use disclosure](#13-ai-use-disclosure)
14. [License](#14-license)

## 1. Overview & motivation

**The problem.** Wildlife cameras produce far more images than people can review by hand, and field sites often lack the bandwidth to send video to the cloud. Running the detector on the device removes both problems and lets a machine react to what it sees in real time.

**What we built.** A ground robot with a USB webcam and a Jetson Orin Nano. A YOLO11s model, fine-tuned on camera-trap photos of ten North American species, runs as a TensorRT FP16 engine at about 30 FPS. A small state machine searches for the animal, confirms it over several frames, aims, and drives up to it.

**Key features**
- Ten species: bird, bobcat, cat, coyote, dog, opossum, rabbit, raccoon, skunk, squirrel.
- Follow all animals or lock onto one species; switch live with a keypress.
- VIEW mode (turn to keep the animal centered) and TRACK mode (drive up until it fills about three quarters of the frame).
- Fully on-device and offline: no cloud, no data leaves the robot.
- Every decision is logged to CSV, and an annotated live view streams to a laptop browser.
- Safe by design: slow motors, a 0.5 s command timeout, and keyboard stop keys.

**Course modules integrated** <!-- CONFIRM: add the M1-M6 numbers for each item below -->
- Edge model deployment and optimization (TensorRT FP16 on the Orin Nano GPU)
- ROS 2 robot control and navigation (camera, follow and motor nodes)
- Dataset curation, privacy and safety considerations (Module 3)

## 2. Demo

![Bird's-eye view of the robot searching, driving to and stopping at an animal card](docs/media/birdseye_tracking.gif.gif)
*Bird's-eye view: the robot searches, drives to the animal card and stops.*

![Live-view screenshot with detection box, confidence, state and FPS](docs/media/8081.png)
*Live view at port 8081: detection box with species and confidence, robot state, and FPS.*

Full demo video: https://youtu.be/G8mhksdHAiU

## 3. System architecture

![Architecture diagram](docs/media/architecture.png)
*Data flow: webcam → camera_node → follow_node (YOLO11s on TensorRT + state machine) → motor_node → L298N → motors.*

| ROS 2 node | Role | Subscribes | Publishes |
|---|---|---|---|
| `camera_node` | Reads the USB webcam and publishes frames | none | `/image_raw` |
| `follow_node` | Runs the detector, the state machine and the live view; logs every decision | `/image_raw` | `/cmd_vel`, `/follow_state` |
| `motor_node` | Converts velocity commands to motor PWM; stops if commands stop for 0.5 s | `/cmd_vel` | none |
| `view_node` (in `bringup.py`) | Shows the raw camera and `/cmd_vel` on port 8080 | `/image_raw`, `/cmd_vel` | none |

`follow_node` parameters (for example `stop_size`, `conf`, `confirm_frames`) can be changed while it runs: `ros2 param set /follow_node stop_size 0.6`.

## 4. Hardware

![The robot](docs/media/Robot.png)
*The robot and test setup.*

| Part | Details |
|---|---|
| Compute | NVIDIA Jetson Orin Nano (course kit) |
| Camera | Logitech USB webcam, run at 320×240, 30 FPS |
| Motor driver | L298N dual H-bridge |
| Motors | Two TT DC gear motors, differential drive |
| Chassis, battery and power bank | TBD |
| Test targets | Printed animal pictures on stands |

**Wiring** (Jetson 40-pin header, BOARD numbering, from `robot_lib.py`)

| L298N | Jetson pin | | L298N | Jetson pin |
|---|---|---|---|---|
| ENA (left PWM) | 29 | | ENB (right PWM) | 32 |
| IN1 | 31 | | IN3 | 15 |
| IN2 | 37 | | IN4 | 33 |

Motor power comes from the battery pack through the L298N; the grounds of the battery, L298N and Jetson must be connected. CAD and 3D-print files:[Link Text](<./docs/STL's for Animal Tracker>)

## 5. Software & libraries

| Library / Framework | Version | Purpose in this project |
|---|---|---|
| JetPack (L4T) / Ubuntu | JetPack 7, Ubuntu 24.04 (L4T release:39.2.2 ) | Jetson OS, CUDA, cuDNN, TensorRT |
| ROS 2 | Jazzy <!-- CONFIRM distro --> | Node communication (`rclpy`) |
| Python | 3.15.3 | All code |
| PyTorch / torchvision | 2.15.0+cu132 (NVIDIA Jetson build) | Model loading and engine export |
| Ultralytics | 8.4.231 | YOLO11s inference, training, TensorRT export |
| TensorRT | 11.4.1 | FP16 engine for 30 FPS inference |
| OpenCV | 5.1.0 | Camera capture, drawing, JPEG streaming |
| NumPy | 2.5.5 | Array handling |
| Jetson.GPIO | 2.1.13 | Motor driver pins |
| busybox | 1.38.0 | Pin-mux setup in `run.sh` (`devmem`) |
| Training only: Ultralytics, pandas, ijson, Pillow, PyYAML, Matplotlib | Ultralytics 8.4.231, pandas 3.1.2, ijson 3.6.0, Pillow 13.0.0, PyYAML 6.0.4, Matplotlib 3.11.2 | Dataset build and training on UVM VACC |

Machine-readable dependencies: [`requirements.txt`](requirements.txt) (robot) and [`training/requirements-vacc.txt`](training/requirements-vacc.txt) (training).

## 6. Installation

Starting from a freshly flashed Jetson Orin Nano.

**1. Flash JetPack 7** (Ubuntu 24.04) with NVIDIA SDK Manager or the SD-card image, then update:
```bash
sudo apt update && sudo apt upgrade -y
```

**2. Install ROS 2 Jazzy** following the [official instructions](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html), then:
```bash
sudo apt install ros-jazzy-ros-base
```

**3. Create the Python environment** (it can see the system ROS 2 and OpenCV packages):
```bash
python3 -m venv --system-site-packages ~/edgeai
source ~/edgeai/bin/activate
```

**4. Install PyTorch and torchvision for Jetson** using NVIDIA's wheels for your JetPack version ([instructions](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)), then the remaining packages:
```bash
git clone https://github.com/<your-team>/<your-repo>.git animal-follower
cd animal-follower
pip install -r requirements.txt
```

**5. Motor pin setup.** `run.sh` sets the Jetson pin mux with `busybox devmem` and runs programs with `sudo` (GPIO and camera access), so install busybox and expect a sudo password prompt on the first launch:
```bash
sudo apt install busybox
```

**6. Model weights.** `best.pt` (19 MB) is included in this repository and attached to the v1.0 release. Build the TensorRT engine **on the Jetson** (engines only work on the GPU and TensorRT version that built them; takes a few minutes):
```bash
python3 export_trt.py            # creates best_320.engine
```

**7. Check the setup** (no wheel motion):
```bash
./run.sh check_ros.py
```

**Datasets** are only needed to retrain; see [`training/README.md`](training/README.md). The pipeline downloads NACTI from LILA BC and expects the Caltech Camera Traps images already converted to YOLO format.

## 7. Usage / how to run

**Terminal 1: start the camera and motors**
```bash
./run.sh bringup.py
```
**Terminal 2: start the follower** (the robot starts PAUSED)
```bash
./run.sh follow_node.py --model best_320.engine --mode track --target all
```
Skip the options to get a start-up menu instead. Open the annotated live view on a laptop joined to the robot's network: `http://192.168.50.1:8081` (raw camera: `:8080`). No internet connection is needed.

| Key | Action |
|---|---|
| `G` | Go (start driving) |
| `Space` | Pause (robot stops, keeps deciding) |
| `M` | Switch VIEW / TRACK mode |
| `T` | Next target: all, bird, bobcat, ... |
| `X` | Quit |

**Expected output:** the robot spins in short steps while it searches (state `SEARCH`); when an animal card appears the state changes to `CONFIRM`, then `AIM` and `DRIVE`, and it stops at `ARRIVED` when the animal fills about three quarters of the frame. Boxes, confidence and FPS are drawn on the live view (see the GIFs above). Each decision is appended to `follow_log.csv`.

**Stopping safely:** press `Space` to pause or `X` to quit; `Ctrl+C` in either terminal stops the wheels; the motor node also stops by itself if no command arrives for 0.5 s. Keep the robot at low speed on a clear floor.

**Other tools:** `./run.sh teleop_node.py` (manual driving), `python3 animal_tracker.py --weights best.pt` (stand-alone multi-object tracker with a web view), `animal_tracker_explained.ipynb` (walk-through of the detection and tracking logic).

**Troubleshooting**
- *"ROS 2 is not installed"*: complete Installation step 2 and re-run `./run.sh check_ros.py`.
- *No camera found*: unplug and replug the webcam, or set `USB_DEVICE` in `config.py`.
- *Robot curves on a straight line*: adjust `LEFT_TRIM` / `RIGHT_TRIM` in `config.py`.
- *Nothing detected*: move the animal closer (inside about 5 ft), reduce glare, and check the lighting.
- *Engine fails to load*: rebuild it on this Jetson with `python3 export_trt.py`.

## 8. Technical approach

### Model and data
- **Detector:** YOLO11s, fine-tuned from `yolo11s.pt`, 10 classes.
- **Data:** Caltech Camera Traps (10,896 training images across the 10 species) plus a capped sample of NACTI from LILA BC (22,704 images, drawn round-robin across cameras), plus 2,368 background images (empty frames, vehicles, pedestrians) to suppress false positives. NACTI boxes come from MegaDetector, filtered for confidence and 1–3 animals per frame.
- **Splits:** strictly by camera location to prevent leakage. Test sets: 11,629 Caltech test images and 2,334 images from held-out NACTI cameras.
- **Training:** 960 px input, 40 epochs with early stopping (patience 10), strong augmentation (scale 0.7, mixup 0.1, expanded HSV, translation), three seeds per setup, on the UVM VACC cluster. Code and run records are in [`training/`](training/).

| Species | Caltech train | NACTI train | Total |
|---|---|---|---|
| bird | 403 | 4,000 | 4,403 |
| bobcat | 665 | 1,500 | 2,165 |
| cat | 1,161 | 0 | 1,161 |
| coyote | 1,249 | 2,500 | 3,749 |
| dog | 647 | 881 | 1,528 |
| opossum | 2,465 | 823 | 3,288 |
| rabbit | 2,156 | 3,000 | 5,156 |
| raccoon | 922 | 3,500 | 4,422 |
| skunk | 209 | 2,500 | 2,709 |
| squirrel | 1,019 | 4,000 | 5,019 |

NACTI contains no domestic cats, which is why cat is our weakest class.

### Edge deployment
`best.pt` is exported to a **TensorRT FP16 engine** at 320 px input (matching the 320×240 camera) with `export_trt.py`. The same detector ran at about 7 FPS under PyTorch inside `follow_node`; the TensorRT engine reaches 30 FPS, the camera's frame rate.

### Control and navigation
`follow_node` turns detections into motion with a small state machine (all thresholds are live-tunable ROS parameters):

| State | Meaning |
|---|---|
| `SEARCH` | Short spins with pauses so the camera can look |
| `CONFIRM` | Something target-like is in view: stand still until it was seen 5 times (`confirm_frames`) |
| `AIM` | Turn to center the animal |
| `DRIVE` | TRACK mode: drive forward while the animal is smaller than `stop_size` |
| `ARRIVED` | Animal fills 75% of the frame (`stop_size`): stop and keep centering |
| `LOST-HOLD` | It just disappeared: stand still briefly |
| `NEAR-HOLD` | TRACK: it vanished while very close, so wait instead of wandering off |
| `RECOVER` | Turn toward the side where it was last seen |

Detections below confidence 0.35, or boxes smaller than 6% of the frame, are ignored.

### Design decisions and alternatives tried
- Moving from 640 px to 960 px input (+0.031 mAP50-95) and stronger augmentation (+0.020) stacked almost linearly. Adding NACTI data was the largest single gain (+0.050 mAP50-95, about ten times the seed-to-seed standard deviation of 0.005).
- Empty background images did not change animal-only validation metrics, but we kept them to reduce false detections.
- Oversampling cat images (e5c) scored 0.447 ± 0.005 mAP50-95 versus 0.452 for plain e5, a difference within about one standard deviation. We deployed e5: `best.pt` is `e5_cct_nacti_960aug`, seed 1.
- Our first live tracker (`animal_tracker.py`, multi-object tracking) ran at 14.8 FPS at 960 px under PyTorch; the ROS 2 follower with a 320 px TensorRT engine replaced it for real-time control.

![mAP ablation](docs/media/map_ablation.png)
*Ablation: mAP50-95 on the Caltech dev set as each change is added.*

## 9. Results & evaluation

### Against our goals

| Goal | Target | Result |
|---|---|---|
| Live inference on the Jetson | At least 15 FPS | **30 FPS** (median over a 689 s run) |
| Better species accuracy than the baseline | Beat v1 (53.8% macro) | **68.9% macro, 72.9% overall** on the Caltech test set |
| Live species accuracy | At least 80% | **About 68%** average at 5 ft; 6 of 10 species at 80% or higher (not met overall) |
| Robot follows a chosen animal end to end | Works live | Yes: search, confirm, aim, drive and arrive demonstrated live <!-- CONFIRM: wording vs Milestone 1 criteria --> |

### Offline accuracy (Caltech test set, 11,629 images)

![Accuracy by species](docs/media/accuracy_by_species.png)
*Per-species accuracy: baseline v1 vs. final model e5 (one seed).*

![Confusion matrix](docs/media/confusion_matrix_e5.png)
*Confusion matrix of the final model, row-normalized (%). "missed" means no detection.*

| Species | Test images | v1 | e5 | Change |
|---|---|---|---|---|
| skunk | 192 | 78.1% | **91.1%** | +13.0 |
| opossum | 3,647 | 82.1% | **89.4%** | +7.3 |
| rabbit | 593 | 80.3% | **86.7%** | +6.4 |
| coyote | 1,575 | 73.7% | **81.8%** | +8.1 |
| bobcat | 1,785 | 50.3% | **70.1%** | +19.8 |
| squirrel | 501 | 29.5% | **59.5%** | +30.0 |
| dog | 465 | 49.0% | **58.7%** | +9.7 |
| bird | 72 | 16.7% | **55.6%** | +38.9 |
| raccoon | 1,757 | 35.1% | **52.4%** | +17.3 |
| cat | 1,042 | 43.3% | **43.5%** | +0.2 |
| **Overall** | 11,629 | 61.3% | **72.9%** | +11.6 |
| **Macro average** | | 53.8% | **68.9%** | +15.1 |

Held-out NACTI cameras (2,334 images): 47.8% → 93.7% overall and 50.7% → 92.4% macro. This jump mostly reflects domain adaptation to the dataset family we added; the Caltech test is the cleaner comparison. Per-species e5 numbers come from a single seed (mAP50-95: 0.452 for e5; 0.447 ± 0.005 over three seeds for e5c).

### Live test on the robot
An informal test with animal pictures shown on a computer screen about 5 ft from the robot, running at 30 FPS. The hit rate was judged by the operator ([data](docs/results/live_species_test.csv)). <!-- CONFIRM: number of trials per species -->

![Live species test](docs/media/live_species_test.png)
*Live hit rate by species at 5 ft. Green = at least 80%.*

At about 10 ft the model confused bobcat, coyote and dog. Cat and squirrel were missed completely, matching the two weakest classes offline.

### System behavior
One logged track-mode run on a rabbit card ([`docs/results/follow_log.csv`](docs/results/follow_log.csv)): 20,662 frames over 689 s, median 30.0 FPS (5th–95th percentile 29.4–30.7). Time in state: SEARCH 60.2%, ARRIVED 23.8%, DRIVE 6.6%, LOST-HOLD 3.3%, NEAR-HOLD 2.7%, RECOVER 2.0%, AIM 1.0%, CONFIRM 0.4%. Mean detection confidence once arrived: 0.93.

![Follow log timeline](docs/media/followlog_timeline.png)
*Robot states (top) and animal size in the frame (bottom) over the run. Each rise to the dashed line is one approach that ends at the stop size.*

## 10. Limitations, ethics & future work

**Known failure cases**
- Cats: 43.5% on the Caltech test set and missed in the live test (NACTI has no domestic cats). Squirrels and small birds are also often missed.
- Bobcat, coyote and dog are confused at about 10 ft; the robot works best inside 5 ft.
- Offline accuracy was measured at the 960 px training setup; the deployed engine uses 320 px input and we did not re-run the full benchmark at that size. <!-- CONFIRM -->
- Automatic MegaDetector labels add unmeasured label noise; e5 per-species results come from one seed.
- The live test used pictures on a screen, scored by eye, so it is a sanity check rather than a rigorous benchmark.

**Bias, privacy and safety (Module 3)**
- Camera-trap data can contain people. We trained with person and vehicle frames as background negatives so the robot does not treat them as animals, and no images or video leave the device.
- The dataset is limited to North American species and camera-trap viewpoints, so performance elsewhere is unknown.
- The robot uses slow motors, a 0.5 s command timeout and keyboard stop keys, and should only be run in a cleared area.

**Future work**
- Add domestic-cat images (for example from other LILA datasets) and more small-animal examples.
- Higher input resolution or image tiling for small and distant animals.
- Collision avoidance while following, and trials with a camera on real footage or live animals.
- A larger, scored live trial (multiple trials per species and distance).

## 11. Repository structure

```
.
├── README.md, LICENSE, requirements.txt, .gitignore
├── best.pt                  # final YOLO11s weights (e5, seed 1)
├── run.sh, ros_env.sh       # launch helpers (load ROS 2, pick Python, start a program)
├── bringup.py               # starts camera_node, motor_node and the raw live view
├── follow_node.py           # the follower: detector + state machine + live view + log
├── animal_lib.py            # detector wrapper, state machine, drawing helpers
├── camera_node.py, motor_node.py, teleop_node.py
├── robot_lib.py, ros_lib.py, config.py, check_ros.py
├── export_trt.py            # best.pt -> TensorRT FP16 engine (run on the Jetson)
├── animal_tracker.py        # stand-alone multi-object tracker with web view
├── animal_tracker_explained.ipynb
├── docs/
│   ├── media/               # GIFs, photos, diagrams, figures used in this README
│   └── results/             # follow_log.csv, live test and accuracy tables
└── training/                # VACC pipeline: notebooks 01-04, workers/, configs, run records
    ├── workers/  runs/  manifests/  baseline_v1/
    └── README.md            # how to rerun data build and training
```

## 12. Acknowledgments & references

- **Course:** the robot base code (`robot_lib.py`, `ros_lib.py`, `config.py`, `camera_node.py`, `motor_node.py`, `bringup.py`, `check_ros.py` and the launch scripts) builds on the ME/EE 5990 course robot starter code from Dr. Alireza Fath, University of Vermont, and the NVIDIA Teaching Kit materials used in class. Thank you to Dr. Fath and our classmates.
- **Compute:** training ran on the UVM Vermont Advanced Computing Center (VACC).
- S. Beery, G. Van Horn, P. Perona. *Recognition in Terra Incognita* (Caltech Camera Traps), ECCV 2018. [arXiv:1807.04975](https://arxiv.org/abs/1807.04975)
- S. Beery, D. Morris, S. Yang. *Efficient Pipeline for Camera Trap Image Review* (MegaDetector), 2019. [arXiv:1907.06772](https://arxiv.org/abs/1907.06772) · [code](https://github.com/agentmorris/MegaDetector)
- LILA BC: [North American Camera Trap Images (NACTI)](https://lila.science/datasets/nacti) and [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps)
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt), [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/), [Jetson.GPIO](https://github.com/NVIDIA/jetson-gpio)

## 13. AI-use disclosure

We used an AI assistant (Claude, by Anthropic) for code drafting and debugging, for the dataset-build and training notebooks, for analysis and plotting, and for drafting this README and our presentation materials. All code was run and tested by the team on the robot and on VACC, and the team reviewed and is responsible for the results reported here. <!-- CONFIRM: edit to match your actual use --> Flowcharts of the AI-assisted code: TBD (links).

## 14. License

Released under the [MIT License](LICENSE). Third-party code, datasets and models keep their own licenses; see the references above.
