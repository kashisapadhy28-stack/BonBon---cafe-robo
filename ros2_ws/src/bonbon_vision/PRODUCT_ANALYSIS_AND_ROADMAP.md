# Bonbon Vision: Commercial Product Analysis & Technical Evolution Roadmap

**Document Version:** 1.0.0  
**Target Platform:** Bonbon Service Robot (Autonomous Mobile Service & Healthcare Robot)  
**Target Hardware:** NVIDIA Jetson Orin Nano / Orin NX / AGX Orin & x86_64 Edge Compute  
**Target Middleware:** ROS 2 Humble / Iron / Jazzy  
**Status:** Architecture Blueprint & Phase-wise Execution Plan  

---

## Table of Contents
1. [Executive Summary & Product Vision](#1-executive-summary--product-vision)
2. [Current Architecture & Codebase Audit](#2-current-architecture--codebase-audit)
   - [2.1 Current Subsystem Breakdown](#21-current-subsystem-breakdown)
   - [2.2 Key Architectural Strengths](#22-key-architectural-strengths)
   - [2.3 Critical Limitations & Technical Debt](#23-critical-limitations--technical-debt)
3. [Prototype vs. Commercial Product Gap Analysis](#3-prototype-vs-commercial-product-gap-analysis)
   - [3.1 Compute & Latency Determinism](#31-compute--latency-determinism)
   - [3.2 3D Spatial Perception & Kinematics (TF2)](#32-3d-spatial-perception--kinematics-tf2)
   - [3.3 Tracking Robustness & State Estimation](#33-tracking-robustness--state-estimation)
   - [3.4 Face Recognition, Biometric Security & Compliance](#34-face-recognition-biometric-security--compliance)
   - [3.5 Safety, Fault Containment & ROS 2 Diagnostics](#35-safety-fault-containment--ros-2-diagnostics)
   - [3.6 Edge MLOps & Fleet Observability](#36-edge-mlops--fleet-observability)
4. [Target Production Architecture](#4-target-production-architecture)
5. [Divided Work Phases (5-Stage Product Roadmap)](#5-divided-work-phases-5-stage-product-roadmap)
   - [Phase 1: Real-Time & Sensor-Calibrated 3D Spatial Foundation](#phase-1-real-time--sensor-calibrated-3d-spatial-foundation)
   - [Phase 2: Edge AI Acceleration & Zero-Copy Pipeline](#phase-2-edge-ai-acceleration--zero-copy-pipeline)
   - [Phase 3: Multi-Object 3D Tracking & Nav2 Fusion](#phase-3-multi-object-3d-tracking--nav2-fusion)
   - [Phase 4: Enterprise Privacy, Biometric Security & Liveness](#phase-4-enterprise-privacy-biometric-security--liveness)
   - [Phase 5: Fleet MLOps, System Safety, Diagnostics & Certification](#phase-5-fleet-mlops-system-safety-diagnostics--certification)
6. [File-by-File Modification & Addition Plan](#6-file-by-file-modification--addition-plan)
7. [Production Quality & Performance KPIs](#7-production-quality--performance-kpis)

---

## 1. Executive Summary & Product Vision

The `bonbon_vision` module is the primary perceptual interface for the **Bonbon Service Robot**. In commercial deployments (healthcare facilities, hospitality, retail, elderly care, and corporate offices), this module must operate as a deterministic, robust, and privacy-compliant perceptual subsystem capable of:

1. **Continuous Real-Time Spatial Situational Awareness:** Detecting, classifying, and tracking humans, service objects, obstacles, and interaction targets in 3D robot-centric and map coordinates.
2. **Safe & Natural Human-Robot Interaction (HRI):** Estimating user gaze/orientation, identifying authorized personnel, recognizing engagement intent, and feeding high-accuracy target states to social navigation (Nav2) and speech dialogue engines.
3. **Fail-Safe Operation & Degraded Self-Healing:** Surviving extreme lighting, camera dropouts, GPU stalls, and thermal throttling without destabilizing the robot navigation or safety supervisor.
4. **Strict Compliance & Data Privacy:** Adhering to GDPR, HIPAA, and CCPA standards through verifiable biometric anonymization, encrypted storage, and policy-driven data isolation.

Currently, `bonbon_vision` possesses a well-structured Python prototype foundation featuring ROS 2 lifecycle management, token-bucket rate limiting, and fallback abstractions. To elevate this package into an industrial-grade product, it requires a structured architectural evolution.

---

## 2. Current Architecture & Codebase Audit

### 2.1 Current Subsystem Breakdown

```
Raw Camera Feeds (Color BGR8 + Depth 32FC1)
   │
   ▼
[VisionNode] (rclpy.lifecycle.LifecycleNode)
   ├── [FrameThrottler]      → Token-bucket rate limiter
   ├── [FrameProcessor]      → CLAHE, resize, basic corruption gates
   ├── [BaseDetector]        → ThreadPoolExecutor with timeout & degraded mode
   │     ├── [YoloDetector]  → Ultralytics PyTorch/ONNX wrapper
   │     └── [MockDetector]  → Synthetic test generator
   ├── [FacePipeline]        → Two-stage detect & match (OpenCV DNN / InsightFace / DeepFace)
   ├── [PrivacyGuard]        → Gaussian blur / pixelate on annotated image copies
   ├── [_SimpleTracker]      → 2D greedy IoU assignment + EMA smoothing
   └── [ModelManager]        → Background thread loading & state tracking
         │
         ├──► /bonbon/vision/objects (DetectedObjectArray)
         ├──► /bonbon/vision/persons (PersonStateArray)
         ├──► /bonbon/vision/annotated_image (Image - optional)
         └──► /bonbon/vision/vision_node/health (ModuleHealth)
```

### 2.2 Key Architectural Strengths

- **Lifecycle Node Discipline:** Follows ROS 2 managed lifecycle (`on_configure`, `on_activate`, `on_deactivate`, `on_cleanup`, `on_shutdown`), allowing clean state transitions and startup sequencing.
- **Fail-Safe Degraded Handling:** `BaseDetector` wraps inference calls in a `ThreadPoolExecutor` with a strict timeout. If inference hangs or models fail to load, `allow_degraded_startup` prevents node crash and emits empty results with health warning flags.
- **Privacy By Design:** Anonymization operates strictly on copies destined for debug topics (`/annotated_image`), leaving the primary inference stream clean while suppressing sensitive identity strings in message payloads.
- **Comprehensive Unit Testing Foundation:** 230+ tests with mock detectors, image fuzzing, and benchmark harnesses that validate rate limiting, lifecycle changes, and corruption handling.

### 2.3 Critical Limitations & Technical Debt

| Component | Current Implementation | Product-Level Limitation |
|---|---|---|
| **Language & Concurrency** | Pure Python (`rclpy` + GIL) | Python thread context switching causes timing jitter. Synchronous message callbacks and memory copies degrade latency at $\ge 30\text{ FPS}$. |
| **Edge Compute Acceleration** | `ultralytics` Python inference | High CPU overhead per inference cycle. Lacks deep hardware pipeline integration (e.g., zero-copy unified memory via NVIDIA VPI, Jetson NvMedia/NvJPEG, or TensorRT C++ runtime). |
| **Spatial 3D & Calibration** | Rough projection: $x = d \sin(\theta), y = d \cos(\theta)$ using static HFOV | Ignores `sensor_msgs/CameraInfo`, lens distortion matrices ($K, D$), and TF2 coordinate frames. Position is not anchored to `base_link` or `map`. |
| **Depth Association** | Median depth over central 50% bbox | Prone to depth bleeding when people stand near walls, background objects, or edge boundaries. |
| **Tracking Pipeline** | Greedy 2D IoU assignment with EMA | Fails under occlusions, rapid movements, and intersecting pedestrian paths. Lacks a Kalman Filter with 3D kinematic velocity estimation and appearance feature matching. |
| **Biometric & Face Security** | Raw unencrypted pickle/sqlite DB; no anti-spoofing | Vulnerable to photo/screen replay attacks. Violates enterprise biometric privacy standards (GDPR/HIPAA). |
| **Diagnostics & Telemetry** | Custom `ModuleHealth` topic at 1 Hz | Not compliant with standard ROS 2 `diagnostic_msgs/DiagnosticArray` and lacks hardware thermal/voltage monitoring. |

---

## 3. Prototype vs. Commercial Product Gap Analysis

### 3.1 Compute & Latency Determinism
- **Current:** Images are received via standard ROS 2 message copies, unpacked from buffers into NumPy arrays, transformed on CPU via OpenCV, and sent to PyTorch runtime.
- **Product Requirement:** Zero-copy image pipeline utilizing ROS 2 Loaned Messages / Shared Memory (Iceoryx / FastDDS SHM), hardware-accelerated color conversion & CLAHE via NVIDIA VPI (Vision Programming Interface) or CUDA kernels, and direct TensorRT engine execution.

### 3.2 3D Spatial Perception & Kinematics (TF2)
- **Current:** Computes approximate bearing from pixel center assuming linear field of view. Calculates position relative to optical frame without robot kinematics awareness.
- **Product Requirement:**
  - Subscribe to `/camera/camera_info` to obtain camera intrinsic matrix $\mathbf{K}$ and rectification parameters.
  - Project pixel $(u, v)$ with depth $Z$ using inverse projection:
    $$\begin{bmatrix} X \\ Y \\ Z \end{bmatrix} = Z \cdot \mathbf{K}^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}$$
  - Integrate with `tf2_ros` to transform all detections into `base_link`, `odom`, and `map` frames with time-stamped extrapolation.
  - Implement pointcloud-based depth clustering (or depth-histogram filtering) to eliminate background noise.

### 3.3 Tracking Robustness & State Estimation
- **Current:** 2D bounding box matching based on IoU threshold ($0.30$). Track lost after 15 empty frames.
- **Product Requirement:**
  - 3D Multi-Object Tracking (MOT) using Extended Kalman Filter (EKF) with continuous state $\mathbf{x} = [x, y, z, \dot{x}, \dot{y}, \dot{z}]^T$.
  - Data association using Mahalanobis distance combined with deep appearance ReID embeddings (ByteTrack / BoT-SORT approach).
  - Robust occlusion management: Maintain dormant tracks up to 5 seconds during visual occlusions and re-identify upon emergence.

### 3.4 Face Recognition, Biometric Security & Compliance
- **Current:** Detects face crop, passes to InsightFace/DeepFace, searches local plaintext dictionary.
- **Product Requirement:**
  - **Liveness & Anti-Spoofing:** Implement Silent Face Anti-Spoofing (texture + depth liveness check) to reject 2D screen/print attacks.
  - **Encrypted Biometric Storage:** Store 512-D face embeddings in an AES-256 encrypted vector index (e.g., SQLite with SQLCipher or embedded FAISS/Qdrant).
  - **Configurable Retention Policies:** Automatic ephemeral identity expiration (e.g., guest profiles wiped after 24 hours).

### 3.5 Safety, Fault Containment & ROS 2 Diagnostics
- **Current:** If YOLO fails consecutively, the node enters degraded mode, publishing empty arrays.
- **Product Requirement:**
  - **Standardized ROS 2 Diagnostics:** Output `diagnostic_msgs/DiagnosticArray` integrated with `diagnostic_aggregator`.
  - **Graceful Fallback Hierarchy:**
    1. Primary: TensorRT YOLOv8 (GPU)
    2. Fallback 1: ONNX / OpenVINO lightweight CPU detector
    3. Fallback 2: Motion/Optical Flow blob detection
    4. Fallback 3: Safety Supervisor Emergency Slow-Down signal
  - **Hardware Environmental Watchdog:** Monitor Jetson thermal zones (`/sys/devices/virtual/thermal/`) and dynamically drop inference frame rate (e.g., $15\text{ Hz} \to 5\text{ Hz}$) before hardware thermal throttling occurs.

### 3.6 Edge MLOps & Fleet Observability
- **Current:** Static weight file loaded from disk path parameter.
- **Product Requirement:**
  - Dynamic parameter reconfiguration (`on_parameter_event`) for thresholds, rates, and privacy policies without node restart.
  - Edge model versioning & hot-swapping via ROS 2 services.
  - Telemetry & Edge Active Learning: Trigger anonymous snapshot capture on low-confidence anomalies (with privacy masking) for fleet-wide model fine-tuning.

---

## 4. Target Production Architecture

```
                                  CAMERA HARDWARE
                   ┌───────────────────────────────────────────┐
                   │  RGB-D Camera (Orbbec / RealSense / ZED)  │
                   └─────────────────────┬─────────────────────┘
                                         │ (V4L2 / GStreamer / NvArgus)
                                         ▼
                                [bonbon_camera_hal]
                     (Zero-Copy / Shared Memory transport via Iceoryx)
                     ┌───────────────────┴───────────────────┐
                     │ /camera/color/image_raw (NV12 / BGR8) │
                     │ /camera/depth/image_raw (32FC1)       │
                     │ /camera/color/camera_info             │
                     └───────────────────┬───────────────────┘
                                         │
 ┌───────────────────────────────────────▼───────────────────────────────────────┐
 │                   bonbon_vision (Production Node Pipeline)                    │
 │                                                                               │
 │  ┌─────────────────────────────────────────────────────────────────────────┐  │
 │  │ 1. Ingestion & Hardware Preprocessing (NVIDIA VPI / CUDA Kernels)      │  │
 │  │    - Zero-copy IPC Ingestion (sensor_msgs LoanedMessage)                │  │
 │  │    - VPI Hardware Debayering, Resize & CLAHE in GPU VRAM               │  │
 │  │    - Sync: message_filters::ApproximateTime(Color, Depth, CameraInfo)  │  │
 │  └────────────────────────────────────┬────────────────────────────────────┘  │
 │                                       │                                       │
 │  ┌────────────────────────────────────▼────────────────────────────────────┐  │
 │  │ 2. Edge Inference Subsystem (TensorRT Engine / DeepStream Backend)     │  │
 │  │    - YOLOv8/v11 TensorRT (FP16 / INT8 calibrated engine)               │  │
 │  │    - Zero-memory-allocation inference buffer pool                      │  │
 │  │    - Dynamic hardware fallback manager (GPU → CPU-OpenVINO → Degraded) │  │
 │  └────────────────────────────────────┬────────────────────────────────────┘  │
 │                                       │                                       │
 │  ┌────────────────────────────────────▼────────────────────────────────────┐  │
 │  │ 3. 3D Spatial De-projection & Depth Clustering Engine                   │  │
 │  │    - Pinhole Intrinsic De-projection: (u, v, Z) → (X, Y, Z)_optical     │  │
 │  │    - Depth Statistical Outlier Removal & Median Kernel                  │  │
 │  │    - TF2 Spatial Transformation: Optical Frame → base_link → map        │  │
 │  └────────────────────────────────────┬────────────────────────────────────┘  │
 │                                       │                                       │
 │  ┌────────────────────────────────────▼────────────────────────────────────┐  │
 │  │ 4. Face & Biometric Intelligence (Privacy Compliant)                   │  │
 │  │    - Fast Face Detection + Silent Anti-Spoofing (Liveness Check)       │  │
 │  │    - 512-D ArcFace Embedding Extraction                                 │  │
 │  │    - AES-256 Encrypted Local Vector Database                            │  │
 │  │    - Real-time ROI Anonymization Engine (Hardware accelerated)          │  │
 │  └────────────────────────────────────┬────────────────────────────────────┘  │
 │                                       │                                       │
 │  ┌────────────────────────────────────▼────────────────────────────────────┐  │
 │  │ 5. Multi-Object 3D State Estimator & Tracker                           │  │
 │  │    - 3D EKF (Position, Velocity, Acceleration)                          │  │
 │  │    - BoT-SORT Association (Spatial Mahalanobis + Visual ReID)          │  │
 │  │    - Gaze / Head Pose & Facing Direction Estimation                     │  │
 │  └────────────────────────────────────┬────────────────────────────────────┘  │
 │                                       │                                       │
 │  ┌────────────────────────────────────▼────────────────────────────────────┐  │
 │  │ 6. Observability, System Health & Diagnostics                          │  │
 │  │    - ROS 2 Standard diagnostic_msgs/DiagnosticArray                     │  │
 │  │    - Jetson Thermal Watchdog & Adaptive FPS Governor                    │  │
 │  │    - Runtime Parameter Hot-Reload Listener                              │  │
 │  └─────────────────────────────────────────────────────────────────────────┘  │
 └───────────────────────────────────────┬───────────────────────────────────────┘
                                         │
                 ┌───────────────────────┼───────────────────────┐
                 │                       │                       │
                 ▼                       ▼                       ▼
    /bonbon/vision/objects     /bonbon/vision/persons       /diagnostics
   (3D BBoxes in 'map' frame)   (3D Tracks, Velocity,     (Standard ROS2 Health
   For Nav2 Costmaps & Target    Gaze, Encrypted ID)      Aggregator & Telemetry)
   Manipulation                  For Social Nav & HRI
```

---

## 5. Divided Work Phases (5-Stage Product Roadmap)

To deliver this transformation reliably, the development is divided into five structured phases.

```
┌───────────────────────────────────────────────────────────────────────────────┐
│                               PRODUCT ROADMAP                                 │
├──────────────┬──────────────┬──────────────┬──────────────────┬───────────────┤
│   PHASE 1    │   PHASE 2    │   PHASE 3    │     PHASE 4      │    PHASE 5    │
│ Real-Time &  │   Edge AI    │ 3D Tracking  │ Enterprise       │ Fleet MLOps,  │
│ 3D Spatial   │ Acceleration │ & Nav2       │ Privacy, Biomet. │ Diagnostics & │
│ Foundation   │ (TensorRT)   │ Fusion       │ & Liveness       │ Certification │
│  (Weeks 1-2) │ (Weeks 3-4)  │ (Weeks 5-6)  │  (Weeks 7-8)     │ (Weeks 9-10)  │
└──────────────┴──────────────┴──────────────┴──────────────────┴───────────────┘
```

---

### Phase 1: Real-Time & Sensor-Calibrated 3D Spatial Foundation
**Focus:** Camera geometry calibration, TF2 kinematics, time synchronization, and zero-copy transport.

#### Objectives
1. **CameraInfo & Time Synchronization:**
   - Integrate `message_filters::ApproximateTimeSynchronizer` (or `ExactTimeSynchronizer`) binding Color Image, Depth Image, and `CameraInfo`.
   - Ingest camera intrinsic parameters ($f_x, f_y, c_x, c_y$) and distortion coefficients.
2. **Accurate 3D Coordinate De-projection:**
   - Replace linear HFOV bearing with true pinhole camera model back-projection.
   - Implement depth pointcloud sampling within the bounding box with statistical depth outlier rejection (removing background wall contamination).
3. **TF2 Coordinate Frame Integration:**
   - Integrate `tf2_ros::Buffer` and `TransformListener`.
   - Publish detected object and person coordinates transformed into `base_link`, `odom`, and `map` coordinates with timestamp matching.
4. **Dynamic Parameter Reconfiguration:**
   - Implement `add_on_set_parameters_callback` to dynamically change confidence thresholds, NMS IoU, and rate limits without restarting the node.

#### Deliverables & Milestones
- `spatial_projector.py` / `spatial_projector.cpp` utility module.
- Point spatial validation tests with simulated camera calibration data.
- Node updates publishing valid `geometry_msgs/PointStamped` in `base_link` frame.

---

### Phase 2: Edge AI Acceleration & Zero-Copy Pipeline
**Focus:** Maximizing throughput and minimizing latency on target hardware (NVIDIA Jetson Orin & x86 GPU).

#### Objectives
1. **TensorRT Native Execution Engine:**
   - Implement a standalone TensorRT inference runner supporting `.engine` files with dynamic batching and FP16/INT8 precision.
   - Pre-allocate GPU input/output memory buffers (CUDA pinned host memory + Device pointers) during `on_configure` to eliminate runtime memory allocation overhead.
2. **VPI / GPU Hardware Preprocessing:**
   - Offload image resizing, debayering/color conversion, and CLAHE to NVIDIA VPI or CUDA streams.
   - Reduce CPU utilization by $>60\%$ during high-throughput $30\text{ FPS}$ multi-stream execution.
3. **Multi-Tier Degradation & Recovery:**
   - Formalize fallback states:
     - `TIER_0 (Optimal)`: TensorRT on GPU at target FPS.
     - `TIER_1 (Throttled)`: TensorRT at reduced FPS if thermal warning is triggered.
     - `TIER_2 (CPU Fallback)`: ONNXRuntime/OpenVINO CPU execution if GPU hangs.
     - `TIER_3 (Degraded)`: Optical flow / motion bounding boxes.
     - `TIER_4 (Fault)`: Node health reporting error; robot enters safe-stop.

#### Deliverables & Milestones
- `tensorrt_detector.py` / C++ backend plugin.
- Benchmark validation report confirming $\le 15\text{ ms}$ end-to-end latency on Jetson Orin.
- Automated fallback transition test suite.

---

### Phase 3: Multi-Object 3D Tracking & Nav2 Fusion
**Focus:** Persistent tracking across occlusions, velocity estimation, and social navigation integration.

#### Objectives
1. **3D Extended Kalman Filter (EKF):**
   - Replace `_Track` EMA with a constant-velocity / constant-acceleration 3D Kalman Filter.
   - State vector: $\mathbf{x} = [x, y, z, v_x, v_y, v_z]^T$ with process noise $\mathbf{Q}$ and measurement noise $\mathbf{R}$ derived from depth uncertainty.
2. **BoT-SORT / ByteTrack Association:**
   - Implement two-stage matching: high-confidence detections matched via 3D Mahalanobis distance, followed by low-confidence recovery.
   - Integrate lightweight appearance ReID feature extractor to handle long-term track continuity through visual occlusions.
3. **Gaze & Facing Direction Estimation:**
   - Implement 3D head/body orientation vector to determine if a person is looking directly at the robot (`facing_robot = True`).
   - Feed person tracking and velocity predictions to Nav2 Social Costmap layers.

#### Deliverables & Milestones
- `tracker_3d.py` with Kalman Filter and Mahalanobis assignment.
- MOTA (Multiple Object Tracking Accuracy) and IDF1 benchmark verification tests.
- Nav2 visual obstacle costmap verification in simulation.

---

### Phase 4: Enterprise Privacy, Biometric Security & Liveness
**Focus:** Commercial security, anti-spoofing, encrypted storage, and regulatory compliance (GDPR/HIPAA).

#### Objectives
1. **Face Anti-Spoofing & Liveness Verification:**
   - Integrate lightweight silent anti-spoofing model (combining color texture analysis and depth curvature) to prevent photo/tablet presentation attacks.
2. **Encrypted Biometric Vector Database:**
   - Implement an encrypted biometric vault (AES-GCM-256) for enrolled face templates.
   - Never store raw biometric face crops; store only non-reversible 512-D normalized unit embeddings.
   - Implement automatic biometric TTL (Time-To-Live) data expiration for visitors.
3. **Hardware-Accelerated Anonymization:**
   - Optimize real-time face blurring and pixelation directly in GPU texture memory before image encoding.
   - Implement ROS 2 DDS Security (SROS2) profile recommendations for topic encryption.

#### Deliverables & Milestones
- `biometric_vault.py` with AES-256 encryption.
- `liveness_detector.py` model wrapper.
- Privacy compliance checklist verification suite.

---

### Phase 5: Fleet MLOps, System Safety, Diagnostics & Certification
**Focus:** Production readiness, fleet telemetry, standard ROS 2 diagnostics, and long-duration stability.

#### Objectives
1. **Standard ROS 2 Diagnostics Aggregation:**
   - Implement `diagnostic_updater::Updater` publishing to `/diagnostics`.
   - Track key telemetry: Frame Drop Rate, GPU/CPU Temperature, Inference Latency Percentiles (P50, P95, P99), Depth Validity Fraction, and Memory Leak monitors.
2. **Jetson Thermal & Hardware Watchdog:**
   - Monitor system power modes (NV Power Mode / clocks) and thermal zones.
   - Implement adaptive frame throttling to avoid thermal throttling under hot ambient conditions.
3. **Edge Active Learning & OTA Telemetry:**
   - Implement edge anomaly trigger: automatically flag frames with low-confidence detections or tracking loss for secure upload to cloud dataset store (with automatic face blurring).
   - Support remote model weight hot-swapping via ROS 2 action server.
4. **Long-Run Endurance & Reliability Testing:**
   - 72-hour continuous burn-in test under varying ambient light (0 lux to 1000 lux) and dynamic camera streams.
   - Automated stress testing verifying zero memory growth and leak-free resource destruction.

#### Deliverables & Milestones
- `vision_diagnostics.py` updating `/diagnostics`.
- `thermal_watchdog.py` monitoring edge compute health.
- Continuous 72-hour automated soak test report.

---

## 6. File-by-File Modification & Addition Plan

### Modifications to Existing Files

| File | Current Role | Planned Modifications |
|---|---|---|
| [`bonbon_vision/nodes/vision_node.py`](file:///home/arc/Robot1/ros2_ws/src/bonbon_vision/bonbon_vision/nodes/vision_node.py) | Main ROS 2 lifecycle node | 1. Add `CameraInfo` subscriber & `message_filters` synchronization.<br>2. Add `tf2_ros` transform buffer.<br>3. Replace 2D tracker with `Tracker3D`.<br>4. Integrate ROS 2 `diagnostic_updater`.<br>5. Add dynamic parameter callback handler. |
| [`bonbon_vision/detectors/base_detector.py`](file:///home/arc/Robot1/ros2_ws/src/bonbon_vision/bonbon_vision/detectors/base_detector.py) | Abstract detector interface | 1. Add tier-based multi-stage degraded mode.<br>2. Support GPU pointer zero-copy tensors.<br>3. Integrate structured latency metrics (P50, P95, P99). |
| [`bonbon_vision/detectors/yolo_detector.py`](file:///home/arc/Robot1/ros2_ws/src/bonbon_vision/bonbon_vision/detectors/yolo_detector.py) | Ultralytics YOLO wrapper | 1. Add native TensorRT engine C++/Python execution path.<br>2. Add pre-allocated CUDA buffer pool.<br>3. Add FP16/INT8 calibration loader. |
| [`bonbon_vision/face/face_pipeline.py`](file:///home/arc/Robot1/ros2_ws/src/bonbon_vision/bonbon_vision/face/face_pipeline.py) | 2-stage face detect & match | 1. Integrate liveness / anti-spoofing stage.<br>2. Replace plaintext DB with `BiometricVault`.<br>3. Add gaze/orientation vector calculation. |
| [`bonbon_vision/preprocessing/frame_processor.py`](file:///home/arc/Robot1/ros2_ws/src/bonbon_vision/bonbon_vision/preprocessing/frame_processor.py) | CLAHE, resize, quality gate | 1. Add NVIDIA VPI / GPU accelerated processing.<br>2. Add depth statistical outlier filtering.<br>3. Implement adaptive CLAHE based on regional luminance. |
| [`bonbon_vision/config/vision_config.py`](file:///home/arc/Robot1/ros2_ws/src/bonbon_vision/bonbon_vision/config/vision_config.py) | Typed dataclass configs | 1. Add `SpatialConfig` (TF2 frames, camera calibration).<br>2. Add `BiometricSecurityConfig` (encryption keys, TTL).<br>3. Add `DiagnosticsConfig` (thermal limits, alert thresholds). |

### New Files to Create

| New File | Component | Purpose |
|---|---|---|
| `bonbon_vision/spatial/spatial_projector.py` | 3D Spatial Geometry | Projects $(u, v, Z) \to (X, Y, Z)$ using intrinsic matrix $\mathbf{K}$ and performs depth outlier filtering. |
| `bonbon_vision/spatial/tf_bridge.py` | Kinematics & TF2 | Transforms optical coordinates to `base_link`, `odom`, and `map` coordinates. |
| `bonbon_vision/tracking/tracker_3d.py` | 3D State Estimation | 3D Extended Kalman Filter and BoT-SORT multi-object tracker. |
| `bonbon_vision/face/liveness_detector.py` | Anti-Spoofing | Depth & texture liveness verification against photo/screen attacks. |
| `bonbon_vision/face/biometric_vault.py` | Biometric Security | AES-256 encrypted vector storage with TTL auto-expiration. |
| `bonbon_vision/diagnostics/vision_diagnostics.py` | System Observability | ROS 2 standard `diagnostic_updater` emitting detailed component metrics. |
| `bonbon_vision/diagnostics/thermal_watchdog.py` | Hardware Guard | Jetson thermal zone monitor and adaptive frame rate governor. |

---

## 7. Production Quality & Performance KPIs

The commercialized `bonbon_vision` module must satisfy the following Key Performance Indicators before product sign-off:

| Metric | Target Specification | Validation Method |
|---|---|---|
| **End-to-End Latency** | $\le 20\text{ ms}$ (P95) on Jetson Orin Nano ($640\times480$) | Continuous benchmark harness |
| **Throughput** | $\ge 25\text{ FPS}$ sustained on GPU | `ros2 topic hz` under real camera load |
| **CPU Utilization** | $\le 25\%$ of 6-core ARM CPU (Jetson Orin) | `htop` / `tegrastats` profiling |
| **Spatial 3D Error** | $\le 3\text{ cm}$ error at $2.0\text{ m}$ distance | Ground-truth Vicon / OptiTrack mocap test |
| **Tracking Identity Switches (IDSW)** | $\le 2$ switches per 100 person-seconds | MOTChallenge evaluation dataset |
| **Liveness Attack Detection (BPCER)** | $\ge 98.5\%$ rejection of screen/print presentation attacks | Presentation Attack Dataset (ISO/IEC 30107-3) |
| **Fault Recovery Duration** | Node restores healthy inference $\le 1.5\text{ s}$ after camera reconnect | Fault injection test |
| **Memory Leak Tolerance** | Zero net memory growth over 72 continuous hours | Automated memory profiling (`valgrind` / `tracemalloc`) |

---

*This document serves as the master engineering roadmap for commercializing `bonbon_vision`.*
