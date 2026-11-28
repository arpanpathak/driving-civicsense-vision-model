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

Real 4K dashcam footage captured at an urban intersection in Seattle (15:13:24 to 15:14:26), processed with YOLO11n detection, optical-flow stationarity estimation, signal-head color classification, and deterministic Rust blockage rules. The ego vehicle holds at the stop line for 32 seconds on a green signal because the far-side exit lane is saturated with 7–8 queued vehicles; the signal then transitions through yellow (`LIGHT CHANGING`) to red (`INTERSECTION KEPT CLEAR`) while a pedestrian crosses the unblocked crosswalk.

<p align="center">
  <a href="demo/civicsense_realworld_seattle_demo.mp4">
    <img src="demo/civicsense_realworld_seattle_demo.webp" alt="CivicSense real-world Seattle dashcam demonstration — green hold, yellow transition, red clear with pedestrian crossing" width="100%"/>
  </a>
  <br/>
  <sub><strong>Live Seattle dashcam preview (2.8× accelerated full 62 s sequence)</strong> — click video to open the full 1080p 30 fps H.264 recording</sub>
</p>

<table width="100%">
  <thead>
    <tr>
      <th width="50%" align="left">
        <img src="https://img.shields.io/badge/HOLD-B91C1C?style=flat-square" alt="HOLD"/> &nbsp;Green Signal · Saturated Exit Lane (<code>STOP! WAIT HERE</code>)
      </th>
      <th width="50%" align="left">
        <img src="https://img.shields.io/badge/CLEAR-047857?style=flat-square" alt="CLEAR"/> &nbsp;Signal Flips Red · Box Unblocked (<code>INTERSECTION KEPT CLEAR</code>)
      </th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">
        <a href="demo/civicsense_realworld_seattle_demo.mp4">
          <img src="demo/shot_realworld_green_hold.jpg" alt="Green light hold while exit lane is full" width="100%"/>
        </a>
        <br/><sub>Ego holds 32 s at stop line while 7–8 vehicles block far-side exit lane</sub>
      </td>
      <td align="center">
        <a href="demo/civicsense_realworld_seattle_demo.mp4">
          <img src="demo/shot_realworld_red_clear.jpg" alt="Signal turns red with intersection kept clear" width="100%"/>
        </a>
        <br/><sub>Crosswalk remains open for pedestrian crossing as signal transitions red</sub>
      </td>
    </tr>
  </tbody>
</table>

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

<table width="100%">
  <thead>
    <tr>
      <th width="27%" align="left">Repository</th>
      <th width="14%" align="center">Submodule</th>
      <th width="36%" align="left">Role &amp; Responsibilities</th>
      <th width="13%" align="center">Stack</th>
      <th width="10%" align="center">License</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>
        <strong><a href="https://github.com/arpanpathak/driving-civicsense-vision-model">driving-civicsense-vision-model</a></strong>
        <br/><sub>Core perception &amp; decision repo (this repo)</sub>
      </td>
      <td align="center"><code>/</code></td>
      <td>YOLOv8n/11n perception, Deep SORT + Kalman tracking, deterministic kinematic engine, research paper &amp; system design</td>
      <td align="center">
        <img src="https://img.shields.io/badge/Rust_2024-1E293B?style=flat-square" alt="Rust 2024"/><br/>
        <img src="https://img.shields.io/badge/TensorRT-047857?style=flat-square" alt="TensorRT"/>
      </td>
      <td align="center"><img src="https://img.shields.io/badge/AGPL--3.0-1D4ED8?style=flat-square" alt="AGPL-3.0"/></td>
    </tr>
    <tr>
      <td>
        <strong><a href="https://github.com/arpanpathak/civicsense-pi-stream">civicsense-pi-stream</a></strong>
        <br/><sub>Edge camera capture daemon</sub>
      </td>
      <td align="center"><code>pi_stream/</code></td>
      <td>Raspberry Pi Zero 2 W CSI camera capture and HTTP MJPEG / UDP broadcast daemon (~50 MB RAM, zero Python)</td>
      <td align="center">
        <img src="https://img.shields.io/badge/Rust-1E293B?style=flat-square" alt="Rust"/><br/>
        <img src="https://img.shields.io/badge/libcamera-0E7490?style=flat-square" alt="libcamera"/>
      </td>
      <td align="center"><img src="https://img.shields.io/badge/MIT-047857?style=flat-square" alt="MIT"/></td>
    </tr>
    <tr>
      <td>
        <strong><a href="https://github.com/arpanpathak/civicsense-stream-client">civicsense-stream-client</a></strong>
        <br/><sub>Standalone pure-Rust detector</sub>
      </td>
      <td align="center"><code>pistream_client/</code></td>
      <td>Async MJPEG stream consumer running YOLOv8n inference via Hugging Face Candle (no Python, no ONNX Runtime)</td>
      <td align="center">
        <img src="https://img.shields.io/badge/Candle-B45309?style=flat-square" alt="Candle"/><br/>
        <img src="https://img.shields.io/badge/Tokio-1E293B?style=flat-square" alt="Tokio"/>
      </td>
      <td align="center"><img src="https://img.shields.io/badge/MIT-047857?style=flat-square" alt="MIT"/></td>
    </tr>
    <tr>
      <td>
        <strong><a href="https://github.com/arpanpathak/civicsense-companion">civicsense-companion</a></strong>
        <br/><sub>Cross-platform mobile HUD</sub>
      </td>
      <td align="center"><code>frontend/</code></td>
      <td>Real-time driver alert dashboard and pipeline telemetry over LAN gRPC (<code>:50051</code>)</td>
      <td align="center">
        <img src="https://img.shields.io/badge/KMP-6D28D9?style=flat-square" alt="KMP"/><br/>
        <img src="https://img.shields.io/badge/gRPC-0E7490?style=flat-square" alt="gRPC"/>
      </td>
      <td align="center"><img src="https://img.shields.io/badge/Apache--2.0-0F766E?style=flat-square" alt="Apache-2.0"/></td>
    </tr>
    <tr>
      <td>
        <strong><a href="https://github.com/arpanpathak/driving-civic-sense-data-crowd">driving-civic-sense-data-crowd</a></strong>
        <br/><sub>Schemas, validators &amp; datasets</sub>
      </td>
      <td align="center"><code>datasets/</code></td>
      <td>7-class YOLO dataset schemas, Rust label/split validators, COCO/BDD100K aggregators, and field ground truth (zero pixels in Git)</td>
      <td align="center">
        <img src="https://img.shields.io/badge/Rust-1E293B?style=flat-square" alt="Rust"/><br/>
        <img src="https://img.shields.io/badge/Python-1D4ED8?style=flat-square" alt="Python"/>
      </td>
      <td align="center"><img src="https://img.shields.io/badge/MIT-047857?style=flat-square" alt="MIT"/></td>
    </tr>
  </tbody>
</table>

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
  <img src="assets/cnn-architecture.svg" alt="CivicSense YOLOv8n CNN architecture: C2f backbone, SPPF, PAN neck, and three decoupled anchor-free detection heads" width="940"/>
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

<table width="100%">
  <thead>
    <tr>
      <th width="16%" align="center">Tier</th>
      <th width="26%" align="left">Hardware &amp; Power</th>
      <th width="36%" align="left">Responsibility</th>
      <th width="22%" align="left">Implementation</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="https://img.shields.io/badge/1_·_Trigger-B45309?style=flat-square" alt="Tier 1"/></td>
      <td><strong>Raspberry Pi Pico</strong><br/><sub>&lt; 0.5 W always-on (optional)</sub></td>
      <td>Low-power sensor triggers and power-state wakeups</td>
      <td><code>RP2040 PIO</code> state machines</td>
    </tr>
    <tr>
      <td align="center"><img src="https://img.shields.io/badge/2_·_Capture-1D4ED8?style=flat-square" alt="Tier 2"/></td>
      <td><strong>Raspberry Pi Zero 2 W</strong><br/><sub>~1 W · Arducam IMX335 CSI</sub></td>
      <td>Headless CSI capture and MJPEG HTTP / UDP streaming</td>
      <td><a href="https://github.com/arpanpathak/civicsense-pi-stream"><code>civicsense-pi-stream</code></a></td>
    </tr>
    <tr>
      <td align="center"><img src="https://img.shields.io/badge/3_·_Inference-047857?style=flat-square" alt="Tier 3"/></td>
      <td><strong>Jetson Orin / Pi 5 + Hailo-8L</strong><br/><sub>7–15 W · or x86 GPU</sub></td>
      <td>YOLO detection, Deep SORT tracking, and kinematic safety engine</td>
      <td>This repo / <a href="https://github.com/arpanpathak/civicsense-stream-client"><code>civicsense-stream-client</code></a></td>
    </tr>
    <tr>
      <td align="center"><img src="https://img.shields.io/badge/4_·_HMI-6D28D9?style=flat-square" alt="Tier 4"/></td>
      <td><strong>Android / iOS Phone</strong><br/><sub>In-vehicle LAN / hotspot</sub></td>
      <td>Live alert dashboard, telemetry, and chronological alert log</td>
      <td><a href="https://github.com/arpanpathak/civicsense-companion"><code>civicsense-companion</code></a></td>
    </tr>
  </tbody>
</table>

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

<table width="100%">
  <thead>
    <tr>
      <th width="29%" align="left">Alert Rule</th>
      <th width="57%" align="left">Trigger Condition</th>
      <th width="14%" align="center">Status</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Blocked Box on Green</strong><br/><sub><code>rule_light</code> · exit-lane check</sub></td>
      <td>Green signal with saturated far-side exit lane or occupied intersection box preventing full clearance</td>
      <td align="center"><img src="https://img.shields.io/badge/Shipped-047857?style=flat-square" alt="Shipped"/></td>
    </tr>
    <tr>
      <td><strong>Yellow Dilemma Zone</strong><br/><sub><code>rule_dilemma</code> · Gazis (1960)</sub></td>
      <td>Ego vehicle cannot safely clear the stop line before red nor stop comfortably within kinematic deceleration bounds</td>
      <td align="center"><img src="https://img.shields.io/badge/Shipped-047857?style=flat-square" alt="Shipped"/></td>
    </tr>
    <tr>
      <td><strong>Red Signal Violation Risk</strong><br/><sub><code>rule_light</code> · RSS stop bound</sub></td>
      <td>Active red phase with ego approach velocity exceeding stopping distance to stop line</td>
      <td align="center"><img src="https://img.shields.io/badge/Shipped-047857?style=flat-square" alt="Shipped"/></td>
    </tr>
    <tr>
      <td><strong>Lead-Vehicle Blocking</strong><br/><sub><code>rule_lead</code> · headway check</sub></td>
      <td>Stationary or slow lead vehicle inside intersection approach envelope</td>
      <td align="center"><img src="https://img.shields.io/badge/Shipped-047857?style=flat-square" alt="Shipped"/></td>
    </tr>
    <tr>
      <td><strong>Signaled Lateral Cut-In</strong><br/><sub><code>rule_cutin</code> · blinker + track</sub></td>
      <td>Adjacent vehicle with active amber blinker, stable track (&ge; 3 frames), lateral velocity (&le; 4 m/s), and predicted intrusion inside ego stopping distance before red</td>
      <td align="center"><img src="https://img.shields.io/badge/Shipped-047857?style=flat-square" alt="Shipped"/></td>
    </tr>
    <tr>
      <td><strong>Stale Sensor Guard</strong><br/><sub><code>rule_stale</code> · freshness check</sub></td>
      <td>Signal-phase or perception frame timestamp exceeds freshness threshold</td>
      <td align="center"><img src="https://img.shields.io/badge/Shipped-047857?style=flat-square" alt="Shipped"/></td>
    </tr>
    <tr>
      <td><strong>Stop Sign Approach</strong><br/><sub>Regulatory deceleration check</sub></td>
      <td>Stop sign detected ahead without matching ego deceleration profile</td>
      <td align="center"><img src="https://img.shields.io/badge/Shipped-047857?style=flat-square" alt="Shipped"/></td>
    </tr>
    <tr>
      <td><strong>Left-Lane Speed Differential</strong><br/><sub>Courtesy hysteresis timer</sub></td>
      <td>Sustained positive speed differential in adjacent right lane (&gt; 5 mph for &gt; 3 s)</td>
      <td align="center"><img src="https://img.shields.io/badge/Experimental-B45309?style=flat-square" alt="Experimental"/></td>
    </tr>
    <tr>
      <td><strong>Road Hazard &amp; Mesh Beacon</strong><br/><sub>Anonymous V2X relay</sub></td>
      <td>Static obstruction, debris, or wildlife in ego corridor; optional anonymous GPS beacon relay</td>
      <td align="center"><img src="https://img.shields.io/badge/Planned-475569?style=flat-square" alt="Planned"/></td>
    </tr>
    <tr>
      <td><strong>Unsignaled Cut &amp; Emergency</strong><br/><sub>Multi-lane + siren optics</sub></td>
      <td>Lateral lane encroachment without blinker; flashing emergency-vehicle light classification</td>
      <td align="center"><img src="https://img.shields.io/badge/Planned-475569?style=flat-square" alt="Planned"/></td>
    </tr>
  </tbody>
</table>

---

## Hardware Targets & Edge Tradeoffs

<table width="100%">
  <thead>
    <tr>
      <th width="29%" align="left">Platform</th>
      <th width="18%" align="center">Target Latency</th>
      <th width="15%" align="center">Power</th>
      <th width="38%" align="left">Deployment Role</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>NVIDIA Jetson Orin Nano Super</strong><br/><sub>67 INT8 TOPS · 8 GB unified RAM</sub></td>
      <td align="center"><img src="https://img.shields.io/badge/~12_ms_INT8-047857?style=flat-square" alt="~12 ms"/></td>
      <td align="center"><code>7–15 W</code></td>
      <td>Primary single-board inference &amp; decision node (recommended)</td>
    </tr>
    <tr>
      <td><strong>Google Coral Dev Board</strong><br/><sub>Edge TPU accelerator</sub></td>
      <td align="center"><img src="https://img.shields.io/badge/~15_ms-0F766E?style=flat-square" alt="~15 ms"/></td>
      <td align="center"><code>2 W</code></td>
      <td>Dedicated low-wattage dashcam Edge TPU node</td>
    </tr>
    <tr>
      <td><strong>Raspberry Pi 5 + Hailo-8L</strong><br/><sub>13 TOPS M.2 AI kit</sub></td>
      <td align="center"><img src="https://img.shields.io/badge/~18_ms-1D4ED8?style=flat-square" alt="~18 ms"/></td>
      <td align="center"><code>8 W</code></td>
      <td>Modular DIY inference &amp; tracking node</td>
    </tr>
    <tr>
      <td><strong>Qualcomm Snapdragon AR1</strong><br/><sub>Wearable NPU</sub></td>
      <td align="center"><img src="https://img.shields.io/badge/~22_ms-6D28D9?style=flat-square" alt="~22 ms"/></td>
      <td align="center"><code>&lt; 500 mW</code></td>
      <td>Lightweight smart-glasses form factor</td>
    </tr>
    <tr>
      <td><strong>Raspberry Pi Zero 2 W</strong><br/><sub>512 MB · ARMv7/ARM64</sub></td>
      <td align="center"><img src="https://img.shields.io/badge/MJPEG_/_UDP-0E7490?style=flat-square" alt="Stream"/></td>
      <td align="center"><code>~1 W</code></td>
      <td>Headless CSI camera capture &amp; streaming daemon</td>
    </tr>
    <tr>
      <td><strong>Raspberry Pi Pico</strong><br/><sub>RP2040 microcontroller</sub></td>
      <td align="center"><img src="https://img.shields.io/badge/GPIO_/_PIO-B45309?style=flat-square" alt="Trigger"/></td>
      <td align="center"><code>&lt; 0.5 W</code></td>
      <td>Always-on sensor trigger co-processor</td>
    </tr>
  </tbody>
</table>

<br/>

<table width="100%">
  <thead>
    <tr>
      <th width="22%" align="left">Dimension</th>
      <th width="39%" align="left"><img src="https://img.shields.io/badge/Cloud_ADAS-64748B?style=flat-square" alt="Cloud ADAS"/></th>
      <th width="39%" align="left"><img src="https://img.shields.io/badge/CivicSense_On--Device_Edge-047857?style=flat-square" alt="CivicSense Edge"/></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Recurring Cost</strong></td>
      <td>Monthly SaaS / telemetry subscription</td>
      <td><strong>Zero subscription</strong> · one-time commodity hardware</td>
    </tr>
    <tr>
      <td><strong>Latency Path</strong></td>
      <td>Cellular uplink + cloud queue + downlink RTT</td>
      <td><strong>Deterministic ms</strong> · direct CSI capture to local verdict</td>
    </tr>
    <tr>
      <td><strong>Power &amp; Bandwidth</strong></td>
      <td>Continuous cellular modem + remote GPU rack</td>
      <td><strong>7–15 W local</strong> · zero video uplink bandwidth</td>
    </tr>
    <tr>
      <td><strong>Data Governance</strong></td>
      <td>Raw exterior/cabin video uploaded off-device</td>
      <td><strong>100% private</strong> · raw video never leaves the vehicle</td>
    </tr>
  </tbody>
</table>

---

## Field Evaluation Methodology

Transferring closed-form kinematic proofs to public roads requires synchronized multi-modal telemetry so runtime inputs match theorem assumptions (Section VI, Table V of the research paper):

<table width="100%">
  <thead>
    <tr>
      <th width="24%" align="left">Sensor Modality</th>
      <th width="29%" align="left">Measured Quantities</th>
      <th width="16%" align="center">Target Accuracy</th>
      <th width="31%" align="left">Evaluation Role</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>GNSS (RTK-capable)</strong></td>
      <td>Position, speed, heading, UTC PPS</td>
      <td align="center"><code>0.02–2 m</code></td>
      <td>Ego trajectory ground truth &amp; master clock</td>
    </tr>
    <tr>
      <td><strong>OBD-II / CAN Bus</strong></td>
      <td>Vehicle speed, brake pressure, steering</td>
      <td align="center"><code>0.1 m/s</code></td>
      <td>Direct ego kinematics reference</td>
    </tr>
    <tr>
      <td><strong>IMU</strong></td>
      <td>Linear acceleration, angular rate</td>
      <td align="center"><code>0.01 g</code></td>
      <td>Longitudinal deceleration &amp; pitch compensation</td>
    </tr>
    <tr>
      <td><strong>Calibrated Camera</strong></td>
      <td>RGB frames at 30–60 fps</td>
      <td align="center"><code>1 px jitter</code></td>
      <td>Perception input (lane/vanishing-point intrinsics)</td>
    </tr>
    <tr>
      <td><strong>Radar / LiDAR</strong></td>
      <td>Range, range rate, 3D point cloud</td>
      <td align="center"><code>0.1 m / 2–3 cm</code></td>
      <td>Lead-vehicle distance ground truth</td>
    </tr>
    <tr>
      <td><strong>V2I / SPaT &amp; Labels</strong></td>
      <td>Signal phase, time-to-red, road outcome</td>
      <td align="center"><code>0.1 s</code></td>
      <td>Confusion-matrix scoring (precision, recall, latency)</td>
    </tr>
  </tbody>
</table>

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
