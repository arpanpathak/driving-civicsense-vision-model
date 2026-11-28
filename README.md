<div align="center">

<img src="assets/logo.svg" alt="CivicSense logo" width="180"/>

# CivicSense

**On-device edge AI perception and deterministic kinematic safety reasoning for urban driving.**

[![CI](https://img.shields.io/github/actions/workflow/status/arpanpathak/driving-civicsense-vision-model/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI)](https://github.com/arpanpathak/driving-civicsense-vision-model/actions)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-2e8b57?style=for-the-badge&logo=gnu&logoColor=white)](LICENSE)
[![Research Paper](https://img.shields.io/badge/Paper-Intersection%20Blockage-14508c?style=for-the-badge&logo=readthedocs&logoColor=white)](https://arpanpathak.github.io/driving-civicsense-vision-model/)
[![System Design](https://img.shields.io/badge/System%20Design-PDF-b1361f?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](system_design/System-Design.pdf)
[![Book](https://img.shields.io/badge/Book-Seeing%20Machines-d9622b?style=for-the-badge&logo=mdbook&logoColor=white)](https://arpanpathak.github.io/seeing-machines-book/foreword.html)

[![Rust 2024](https://img.shields.io/badge/Rust-2024%20edition-000000?style=for-the-badge&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![NVIDIA Jetson](https://img.shields.io/badge/NVIDIA-Jetson%20Orin-76b900?style=for-the-badge&logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)
[![YOLO v8/v11](https://img.shields.io/badge/Detection-YOLO%20v8%2Fv11%20ONNX-005ced?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![KMP Companion](https://img.shields.io/badge/Companion-Kotlin%20Multiplatform-7f52ff?style=for-the-badge&logo=kotlin&logoColor=white)](https://github.com/arpanpathak/civicsense-companion)
[![Data Pack](https://img.shields.io/badge/Datasets-Data%20Pack-2f7f86?style=for-the-badge&logo=databricks&logoColor=white)](https://github.com/arpanpathak/driving-civic-sense-data-crowd)

</div>

---

## Real-World Dashcam Demonstration

Real 4K dashcam footage captured at an urban intersection in Seattle (2024-03-10, 15:13:24 to 15:14:26), processed with YOLO11n detection, optical-flow stationarity estimation, signal-head color classification, and deterministic Rust blockage rules. The ego vehicle holds at the stop line for 32 seconds on a green signal because the far-side exit lane is saturated with 9–13 queued vehicles; the signal then transitions through yellow to red while a pedestrian crosses the unblocked crosswalk.

| Green light, saturated exit lane (`STOP! WAIT HERE`) | Signal flips red (`INTERSECTION KEPT CLEAR`) |
| :---: | :---: |
| [![Green light hold while exit lane is full](demo/shot_realworld_green_hold.jpg)](demo/civicsense_realworld_seattle_demo.mp4) | [![Signal turns red with intersection kept clear](demo/shot_realworld_red_clear.jpg)](demo/civicsense_realworld_seattle_demo.mp4) |

- **Full 1080p real-world demo (62 s, H.264):** [`demo/civicsense_realworld_seattle_demo.mp4`](demo/civicsense_realworld_seattle_demo.mp4)
- **Additional real-footage demos:** [`demo/civicsense_intersection_demo.mp4`](demo/civicsense_intersection_demo.mp4) · [`demo/civicsense_kitti_demo.mp4`](demo/civicsense_kitti_demo.mp4)

---

## Overview

**CivicSense** is an open-source, aftermarket driver-assistance perception and decision system written in Rust. It couples neural object detection and multi-object tracking with a formally verified, zero-training kinematic decision engine to detect intersection box-blocking, dilemma-zone conflicts, lane-discipline failures, unsafe signaled cut-ins, and road hazards.

All capture, inference, tracking, and decision logic execute locally on edge hardware (targeting NVIDIA Jetson Orin Nano Super / Orin NX at 7–15 W). No raw video leaves the vehicle, and no cloud service or recurring subscription is required.

### Core Engineering Principles

- **Zero-cloud privacy:** Camera capture, neural inference, tracking, and alert generation remain strictly on-device. Optional V2X hazard beacons transmit only anonymous GPS coordinates and hazard classifications.
- **Deterministic safety reasoning:** Neural networks perceive objects; closed-form physics makes safety decisions. The decision engine is a dependency-free Rust crate with reproducible outputs (`same input -> same verdict`), backed by formal proofs and exhaustive state verification.
- **Right-sized edge compute:** Runs on a single NVIDIA Jetson Orin board (~12 ms INT8 inference, 7–15 W), or decomposes cleanly into a distributed multi-board topology (Raspberry Pi Zero 2 W capture node + edge inference node + mobile companion) when dedicated Jetson hardware is unavailable.

---

## CivicSense Ecosystem

| Repository | Submodule Path | Role | Stack | License |
| :--- | :--- | :--- | :--- | :--- |
| **[driving-civicsense-vision-model](https://github.com/arpanpathak/driving-civicsense-vision-model)** *(this repo)* | `/` | Core perception, Deep SORT + Kalman tracking, kinematic decision engine, research paper, and system design | Rust (edition 2024), ONNX Runtime, TensorRT | AGPL-3.0 |
| **[civicsense-pi-stream](https://github.com/arpanpathak/civicsense-pi-stream)** | `pi_stream/` | Low-overhead Raspberry Pi Zero 2 W CSI camera capture and HTTP MJPEG / UDP broadcast daemon (~50 MB RAM, zero Python) | Rust, `rpicam-vid`, Docker multi-arch | MIT |
| **[civicsense-stream-client](https://github.com/arpanpathak/civicsense-stream-client)** | `pistream_client/` | Standalone pure-Rust MJPEG stream client running YOLOv8n inference via Hugging Face Candle (no Python, no ONNX Runtime) | Rust, Candle, Tokio, `imageproc` | MIT |
| **[civicsense-companion](https://github.com/arpanpathak/civicsense-companion)** | `frontend/` | Cross-platform mobile HUD receiving real-time alerts and pipeline telemetry over gRPC | Kotlin Multiplatform, Jetpack Compose, SwiftUI, gRPC | Apache-2.0 |
| **[driving-civic-sense-data-crowd](https://github.com/arpanpathak/driving-civic-sense-data-crowd)** | `datasets/` | 7-class YOLO dataset schemas, Rust label/split validators, COCO/BDD100K aggregators, and field-validation ground truth (zero pixels in Git) | Rust, Python | MIT |

---

## System Architecture

### Runtime Pipeline

Every frame progresses through a four-stage on-device dataflow: **perceive -> track -> reason -> alert**.

<p align="center">
  <img src="assets/pipeline-flow.svg" alt="CivicSense runtime pipeline: camera frame -> YOLOv8n ONNX -> NMS -> Deep SORT + Kalman -> kinematic modules -> alert priority engine -> HMI" width="960"/>
</p>

1. **Perception:** Incoming frames are letterboxed to `640×640` and evaluated by an anchor-free YOLOv8n / YOLO11n detector (INT8 quantized via ONNX Runtime or TensorRT) trained across 7 traffic-domain classes (`stop_sign`, `traffic_light`, `crosswalk`, `vehicle`, `truck`, `bus`, `intersection_zone`), followed by class-aware non-maximum suppression.
2. **Tracking:** A custom Rust Deep SORT tracker paired with a constant-velocity Kalman filter maintains stable track IDs across frames, smooths longitudinal and lateral velocity estimates, and assigns vehicles to ego or adjacent lanes.
3. **Kinematic Reasoning:** Pure, deterministic rule modules evaluate intersection clearance, dilemma-zone boundaries, lead-vehicle headway, signaled lateral cut-ins, and sensor staleness in O(n) time per frame.
4. **Alert Prioritization & Output:** A severity-ordered arbiter emits a single unambiguous warning (`Safe`, `Caution`, `Warning`, or `Critical`) to local audio/HMI outputs and streams structured events to the companion app over gRPC (`:50051`).

### Perception Network (YOLOv8n)

The baseline detector pairs a C2f backbone (stage repeats `3/6/6/3`, channels `16` to `256`) and SPPF pooling with a PAN multi-scale neck and three decoupled anchor-free detection heads across `80×80`, `40×40`, and `20×20` feature maps (`8,400` candidate anchors decoded by `AnchorGrid` in `src/detection/yolo.rs`, predicting `4` bounding-box coordinates plus `7` class logits per anchor).

<p align="center">
  <img src="https://raw.githubusercontent.com/arpanpathak/driving-civic-sense-data-crowd/main/assets/cnn-architecture.svg" alt="CivicSense YOLOv8n CNN architecture: C2f backbone, SPPF, PAN neck, and three decoupled anchor-free detection heads" width="900"/>
</p>

### Deployment Topologies

**Single-Board Deployment (Recommended):** An **NVIDIA Jetson Orin Nano Super** (67 INT8 TOPS, 8 GB unified memory, 7–15 W) or **Jetson Orin NX** executes the entire perception, tracking, and decision stack directly from a CSI camera with zero network hops.

```text
[ CSI Camera ] ──► [ Jetson Orin (YOLO + Deep SORT + Kinematic Engine) ] ──► [ KMP Companion (gRPC) ]
```

**Distributed Edge Topology (Commodity Fallback):** When deploying on constrained hardware without a Jetson, workload responsibilities partition across dedicated nodes over a local in-vehicle hotspot so no board thermal-throttles:

<p align="center">
  <img src="assets/pipeline.svg" alt="CivicSense distributed edge pipeline: Pi Pico trigger plane, Pi Zero capture daemon, edge inference node, and KMP companion app" width="860"/>
</p>

| Tier | Hardware | Responsibility | Implementation |
| :--- | :--- | :--- | :--- |
| **1. Trigger (optional)** | Raspberry Pi Pico (< 0.5 W) | Low-power sensor triggers and power-state wakeups | RP2040 PIO state machines |
| **2. Capture** | Raspberry Pi Zero 2 W (~1 W) + Arducam IMX335 | Headless CSI capture and MJPEG HTTP/UDP streaming | [`civicsense-pi-stream`](https://github.com/arpanpathak/civicsense-pi-stream) |
| **3. Inference & Decision** | Jetson Orin Nano Super, Pi 5 + Hailo-8L, or x86 GPU | YOLO detection, tracking, and kinematic safety engine | This repository / [`civicsense-stream-client`](https://github.com/arpanpathak/civicsense-stream-client) |
| **4. Companion HMI** | Android / iOS phone | Live alert dashboard, telemetry, and alert history | [`civicsense-companion`](https://github.com/arpanpathak/civicsense-companion) |

---

## Formal Kinematic Engine, Paper & Book

CivicSense's intersection safety module formalizes the classical Gazis–Herman–Maradudin (1960) **dilemma zone** alongside Mobileye Responsibility-Sensitive Safety (RSS) longitudinal stopping bounds. Five severity-ordered rules execute sequentially:

```text
rule_light ──► rule_dilemma ──► rule_lead ──► rule_cutin ──► rule_stale
```

Each rule is a pure function over synchronized ego state, signal phase, and tracked obstacles, verified by 50 unit and property tests including a **10,000-scene Monte Carlo simulation** and a **15,840-state exhaustive state-space enumeration**.

- **Research Paper (HTML):** [Deterministic Intersection Blockage Prediction: A Kinematic Framework with Mathematical Proofs and a Modular Rust Implementation](https://arpanpathak.github.io/driving-civicsense-vision-model/)
- **Complete Proofs Appendix:** [Five Theorems & Formal Proofs](https://arpanpathak.github.io/driving-civicsense-vision-model/appendix.html)
- **Paper Artifacts:** [`research_paper/paper.pdf`](research_paper/paper.pdf) · [`research_paper/paper.tex`](research_paper/paper.tex) · [`research_paper/reviews/`](research_paper/reviews/)
- **System Design Document:** [`system_design/README.md`](system_design/README.md) · [`system_design/System-Design.pdf`](system_design/System-Design.pdf)
- **Companion Book:** [*Seeing Machines: Deep Learning & Computer Vision from Python to Bare Metal*](https://arpanpathak.github.io/seeing-machines-book/foreword.html)

---

## Alert Specification

The table below distinguishes rules implemented and verified in the shipped Rust decision engine from modules planned for future releases.

| Alert | Trigger Condition | Status |
| :--- | :--- | :--- |
| **Blocked Box on Green** | Green signal with saturated far-side exit lane or occupied intersection box preventing full clearance | Shipped |
| **Yellow Dilemma Zone** | Ego vehicle cannot safely clear the stop line before red nor stop comfortably within kinematic deceleration bounds | Shipped |
| **Red Signal Violation Risk** | Active red phase with ego approach velocity exceeding stopping distance to stop line | Shipped |
| **Lead-Vehicle Blocking** | Stationary or slow lead vehicle inside intersection approach envelope | Shipped |
| **Signaled Lateral Cut-In (`rule_cutin`)** | Adjacent vehicle with active amber blinker, stable track (≥ 3 frames), plausible lateral velocity (≤ 4 m/s), and predicted intrusion inside ego stopping distance before red | Shipped |
| **Stale Sensor Guard (`rule_stale`)** | Signal-phase or perception frame timestamp exceeds freshness threshold | Shipped |
| **Stop Sign Approach** | Stop sign detected ahead without matching ego deceleration profile | Shipped |
| **Left-Lane Speed Differential** | Sustained positive speed differential in adjacent right lane (> 5 mph for > 3 s) | Experimental |
| **Road Hazard & Mesh Beacon** | Static obstruction, debris, or wildlife in ego corridor; optional anonymous GPS beacon relay | Planned |
| **Unsignaled Multi-Lane Cut & Emergency Vehicle** | Lateral lane encroachment without blinker; flashing emergency-vehicle light classification | Planned |

---

## Hardware Targets & Edge Tradeoffs

| Platform | Target Inference Latency | Power Envelope | Deployment Role |
| :--- | :--- | :--- | :--- |
| **NVIDIA Jetson Orin Nano Super** | ~12 ms (INT8) | 7–15 W | Primary single-board inference & decision node (67 INT8 TOPS, 8 GB) |
| **Qualcomm Snapdragon AR1** | ~22 ms | < 500 mW | Lightweight smart-glasses form factor |
| **Google Coral Dev Board** | ~15 ms | 2 W | Dedicated dashcam Edge TPU node |
| **Raspberry Pi 5 + Hailo-8L** | ~18 ms | 8 W | Modular DIY inference node |
| **Raspberry Pi Zero 2 W** | Capture & MJPEG/UDP stream | ~1 W | Headless CSI camera streamer |
| **Raspberry Pi Pico** | GPIO / PIO trigger plane | < 0.5 W | Always-on sensor co-processor |

| Architectural Dimension | Cloud-Dependent ADAS | CivicSense (On-Device Edge) |
| :--- | :--- | :--- |
| **Recurring Cost** | Monthly SaaS / telemetry subscription | One-time commodity hardware, zero subscription |
| **Latency Path** | Cellular uplink + cloud queue + downlink RTT | Local CSI capture to decision verdict in milliseconds |
| **Power & Bandwidth** | Continuous cellular modem + remote GPU rack | 7–15 W local envelope, zero video uplink |
| **Data Governance** | Raw exterior/cabin video uploaded off-device | 100% local processing; raw video never leaves the car |

---

## Field Evaluation Methodology

Transferring closed-form kinematic proofs to public roads requires synchronized multi-modal telemetry so runtime inputs match theorem assumptions (Section VI, Table V of the research paper):

| Modality | Measured Quantities | Target Accuracy | Evaluation Role |
| :--- | :--- | :--- | :--- |
| **GNSS (RTK-capable)** | Position, speed, heading, UTC PPS | 0.02–2 m | Ego trajectory ground truth and master clock |
| **OBD-II / CAN Bus** | Vehicle speed, brake pressure, steering | 0.1 m/s | Direct ego kinematics |
| **IMU** | Linear acceleration, angular rate | 0.01 g | Longitudinal deceleration and pitch compensation |
| **Calibrated Camera** | RGB at 30–60 fps | 1 px jitter | Perception input (intrinsics recovered via lane/vanishing-point calibration) |
| **Radar / LiDAR** | Range, range rate, 3D point cloud | 0.1 m / 2–3 cm | Lead-vehicle distance reference |
| **V2I / SPaT & Manual Labels** | Signal phase, time-to-red, ground-truth outcome | 0.1 s | Confusion matrix scoring (precision, recall, alert latency) |

Schema definitions, Rust validators, and seed ground-truth manifests live in [`driving-civic-sense-data-crowd`](https://github.com/arpanpathak/driving-civic-sense-data-crowd).

---

## Quick Start

### Prerequisites

- **Rust 1.85+** (edition 2024)
- **JDK 17** (only if building the Android companion app)

### 1. Clone and Run the Pipeline

```bash
git clone --recurse-submodules https://github.com/arpanpathak/driving-civicsense-vision-model.git
cd driving-civicsense-vision-model

# Download a test YOLO ONNX model
./scripts/download_test_model.sh

# Run inference and visualization on a local video
cargo run -- run --source demo/civicsense_realworld_seattle_demo.mp4 --visualize
```

### 2. Use the Standalone Kinematic Decision Engine

The decision engine has zero external runtime dependencies and can be embedded directly as a Rust library:

```rust
use civicsense::decision::evaluate_safety;
use civicsense::models::{EgoState, LightState};

// Dilemma zone: 14 m/s, 25 m to stop line, yellow phase with 3.5 s remaining.
let ego = EgoState { speed: 14.0, distance_to_stop_line: 25.0 };
let level = evaluate_safety(&ego, &[], LightState::Yellow, 3.5);
println!("{level:?}"); // Critical
```

Run the full verification suite (50 tests covering unit invariants, 10,000-scene Monte Carlo simulation, and 15,840-state exhaustive enumeration):

```bash
cargo test
```

### 3. Build the Mobile Companion App

```bash
cd frontend
./gradlew :androidApp:assembleDebug
```

See [`civicsense-companion`](https://github.com/arpanpathak/civicsense-companion) for iOS SwiftUI build instructions and the gRPC service contract.

### 4. Cloud GPU Training

To train custom 7-class YOLO weights on spot cloud GPUs (RTX 3090 / 4090), see [`CLOUD_TRAINING.md`](CLOUD_TRAINING.md).

---

## Credits

The convolutional neural network and object-detection foundations behind CivicSense's perception stack were learned through [Amazon Machine Learning University (MLU)](https://aws.amazon.com/machine-learning/mlu/) and its open-source [Accelerated Computer Vision curriculum](https://github.com/aws-samples/aws-machine-learning-university-accelerated-cv).

---

## License & Contributing

- **Core repository (`driving-civicsense-vision-model`):** Licensed under **GNU AGPL-3.0** ([`LICENSE`](LICENSE)). Commercial use, modification, and deployment are permitted, provided derivative services release their source under AGPL-3.0.
- **Submodules:** Streaming plumbing ([`civicsense-pi-stream`](https://github.com/arpanpathak/civicsense-pi-stream), [`civicsense-stream-client`](https://github.com/arpanpathak/civicsense-stream-client)) and dataset tooling ([`driving-civic-sense-data-crowd`](https://github.com/arpanpathak/driving-civic-sense-data-crowd)) are **MIT**-licensed; the mobile companion ([`civicsense-companion`](https://github.com/arpanpathak/civicsense-companion)) is **Apache-2.0**-licensed.

Contributions are welcome across Rust perception/tracking, Kotlin Multiplatform UI, embedded hardware enclosures, and labeled field-validation datasets. See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODING_STANDARDS.md`](CODING_STANDARDS.md).
