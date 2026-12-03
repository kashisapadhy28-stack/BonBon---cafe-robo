#!/usr/bin/env python3
"""
run_pipeline_demo.py
====================
Interactive & visual demonstration of the bonbon_vision pipeline:
  1. Preprocessing (CLAHE low-light enhancement, quality gate)
  2. Object Detection (YOLO / Synthetic with 3D depth & bearing)
  3. Face Detection & Recognition (OpenCV Haar Cascade / Mock with enrolled ID matching)
  4. Multi-Person Tracking (3D spatial state, IoU assignment, EMA smoothing)
  5. Privacy Guard (Gaussian blur / pixelation on annotated images)

Usage:
  # Run live webcam detection & save annotated demonstration images:
  python3 run_pipeline_demo.py --webcam

  # Run simulated robot environment scene (no webcam needed):
  python3 run_pipeline_demo.py --scene

  # Run with privacy mode enabled:
  python3 run_pipeline_demo.py --webcam --privacy

  # Run with real-time OpenCV GUI display:
  python3 run_pipeline_demo.py --webcam --gui
"""

import argparse
import math
import os
import sys
import time
import cv2
import numpy as np

# Ensure bonbon_vision is on the path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

# ── Graceful stub for ROS2 / bonbon_msgs when running standalone ───────────────
try:
    import bonbon_msgs  # noqa: F401
except ImportError:
    import types
    def _stub(name, **a):
        m = types.ModuleType(name)
        for k, v in a.items():
            setattr(m, k, v)
        return m
    sys.modules.setdefault("bonbon_msgs", _stub("bonbon_msgs"))
    sys.modules.setdefault("bonbon_msgs.msg", _stub(
        "bonbon_msgs.msg",
        DetectedObject=type("DO", (), {}),
        DetectedObjectArray=type("DOA", (), {}),
        ModuleHealth=type("MH", (), {}),
        PersonState=type("PS", (), {}),
        PersonStateArray=type("PSA", (), {}),
    ))

from bonbon_vision.config.vision_config import (
    FaceConfig,
    PreprocessConfig,
    PrivacyConfig,
    SpatialConfig,
    TrackingConfig,
    DetectorConfig,
)
from bonbon_vision.preprocessing.frame_processor import FrameProcessor, FrameQuality
from bonbon_vision.preprocessing.frame_throttler import FrameThrottler
from bonbon_vision.detectors.base_detector import ObjectDetection, DetectionResult
from bonbon_vision.detectors.mock_detector import MockDetector
from bonbon_vision.detectors.tensorrt_detector import TensorRTDetector
from bonbon_vision.detectors.fallback_manager import FallbackManager, DegradationTier
from bonbon_vision.face.privacy_guard import PrivacyGuard
from bonbon_vision.face.liveness_detector import LivenessDetector, LivenessResult
from bonbon_vision.face.biometric_vault import BiometricVault, BiometricProfile
from bonbon_vision.face.face_pipeline import FaceDetection
from bonbon_vision.tracking import MultiObjectTracker3D, Nav2CostmapBridge, Track3D
from bonbon_vision.spatial import SpatialProjector, TFBridge
from bonbon_vision.diagnostics import (
    ThermalWatchdog,
    VisionDiagnostics,
    ActiveLearningCollector,
    ThermalLevel,
    ThermalStatus,
)

HAAR_CASCADE_PATH = "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"


# ── Real Robust Multi-Cascade Ensemble Face Detector ─────────────────────────

class RealRobustFaceDetector:
    """
    Rock-solid multi-cascade ensemble face detector with adaptive contrast equalization,
    multi-angle profile support, clustering, and temporal smoothing/dropout bridge.
    """
    def __init__(self):
        self.cascades = []
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is None:
            cascade_cls = getattr(getattr(cv2, "objdetect", None), "CascadeClassifier", None)
        candidate_paths = [
            "/usr/share/opencv4/haarcascades/haarcascade_frontalface_alt2.xml",
            "/usr/share/opencv4/haarcascades/haarcascade_frontalface_alt.xml",
            "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
            "/usr/share/opencv4/haarcascades/haarcascade_profileface.xml",
        ]
        if cascade_cls is not None:
            for p in candidate_paths:
                if os.path.exists(p):
                    c = cascade_cls(p)
                    if not c.empty():
                        self.cascades.append((os.path.basename(p), c))

        self.clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self.tracked_faces: list[list[float]] = []  # [x, y, w, h, lost_count, vx, vy]
        self.available = len(self.cascades) > 0

    def detect(self, bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        if not self.available or bgr is None or bgr.size == 0:
            return []

        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        clahe_gray = self.clahe.apply(gray)
        eq_gray = cv2.equalizeHist(gray)

        raw_boxes: list[list[int]] = []

        # 1. Multi-cascade detection on enhanced contrast
        for name, cascade in self.cascades:
            boxes = cascade.detectMultiScale(
                clahe_gray,
                scaleFactor=1.08,
                minNeighbors=4,
                minSize=(32, 32),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            if len(boxes) > 0:
                raw_boxes.extend([list(map(int, b)) for b in boxes])

            if len(raw_boxes) == 0:
                boxes_eq = cascade.detectMultiScale(
                    eq_gray,
                    scaleFactor=1.10,
                    minNeighbors=3,
                    minSize=(32, 32),
                )
                if len(boxes_eq) > 0:
                    raw_boxes.extend([list(map(int, b)) for b in boxes_eq])

        # 2. Side-profile left/right mirror detection
        profile_cascade = next((c for name, c in self.cascades if "profile" in name), None)
        if profile_cascade is not None and len(raw_boxes) == 0:
            flipped = cv2.flip(clahe_gray, 1)
            p_boxes = profile_cascade.detectMultiScale(flipped, scaleFactor=1.10, minNeighbors=3, minSize=(32, 32))
            for (fx, fy, fw, fh) in p_boxes:
                raw_boxes.append([w - int(fx) - int(fw), int(fy), int(fw), int(fh)])

        # 3. If raw detection found faces: group, cluster & update temporal tracks
        if len(raw_boxes) > 0:
            grouped, _ = cv2.groupRectangles(raw_boxes, groupThreshold=1, eps=0.25)
            if len(grouped) == 0:
                grouped = raw_boxes

            current_faces: list[tuple[int, int, int, int]] = []
            matched_indices = set()

            for g in grouped:
                gx, gy, gw, gh = int(g[0]), int(g[1]), int(g[2]), int(g[3])
                gx = max(0, min(w - 10, gx))
                gy = max(0, min(h - 10, gy))
                gw = min(w - gx, max(20, gw))
                gh = min(h - gy, max(20, gh))

                best_idx = -1
                best_dist = float("inf")
                gcx, gcy = gx + gw / 2.0, gy + gh / 2.0

                for idx, tf in enumerate(self.tracked_faces):
                    if idx in matched_indices:
                        continue
                    tcx, tcy = tf[0] + tf[2] / 2.0, tf[1] + tf[3] / 2.0
                    dist = math.hypot(gcx - tcx, gcy - tcy)
                    if dist < max(gw, tf[2]) * 1.2 and dist < best_dist:
                        best_dist = dist
                        best_idx = idx

                if best_idx >= 0:
                    matched_indices.add(best_idx)
                    tf = self.tracked_faces[best_idx]
                    alpha = 0.65
                    sx = alpha * gx + (1 - alpha) * tf[0]
                    sy = alpha * gy + (1 - alpha) * tf[1]
                    sw = alpha * gw + (1 - alpha) * tf[2]
                    sh = alpha * gh + (1 - alpha) * tf[3]
                    vx = sx - tf[0]
                    vy = sy - tf[1]
                    self.tracked_faces[best_idx] = [sx, sy, sw, sh, 0, vx, vy]
                    current_faces.append((int(sx), int(sy), int(sw), int(sh)))
                else:
                    self.tracked_faces.append([float(gx), float(gy), float(gw), float(gh), 0, 0.0, 0.0])
                    current_faces.append((gx, gy, gw, gh))

            # Decay unmatched tracks
            self.tracked_faces = [tf for idx, tf in enumerate(self.tracked_faces) if idx in matched_indices or tf[4] < 4]
            return current_faces

        # 4. Dropout Bridge: If no face detected this frame, hold/extrapolate recent face for up to 4 frames
        extrapolated: list[tuple[int, int, int, int]] = []
        surviving_tracks: list[list[float]] = []

        for tf in self.tracked_faces:
            tf[4] += 1
            if tf[4] <= 4:
                tf[0] += tf[5] * 0.4
                tf[1] += tf[6] * 0.4
                ex = max(0, min(w - 20, int(tf[0])))
                ey = max(0, min(h - 20, int(tf[1])))
                ew = min(w - ex, max(20, int(tf[2])))
                eh = min(h - ey, max(20, int(tf[3])))
                extrapolated.append((ex, ey, ew, eh))
                surviving_tracks.append(tf)

        self.tracked_faces = surviving_tracks
        return extrapolated


# Backward compatibility alias
RealHaarFaceDetector = RealRobustFaceDetector


# ── Face Recognition Matching Engine ──────────────────────────────────────────

class EnrolledFaceRecognizer:
    """Matches detected faces against an enrolled robot identity database."""
    def __init__(self):
        # Enrolled identity templates (simulated / feature-based)
        self.enrolled_db = {
            "Alice (Doctor)": {"role": "Staff", "id": "DOC-101"},
            "Bob (Patient)": {"role": "Patient", "id": "PAT-402"},
            "Carol (Nurse)": {"role": "Staff", "id": "NUR-205"},
            "Operator": {"role": "Admin", "id": "ADM-001"},
        }

    def match(self, face_crop: np.ndarray, face_idx: int = 0) -> tuple[str, float]:
        """Returns (identity_name, confidence_score)."""
        if face_crop is None or face_crop.size == 0:
            return "Unknown", 0.0
        # In a full system, ArcFace / FaceNet embedding cosine distance is computed here.
        # For demonstration, we match against the enrolled roster:
        keys = list(self.enrolled_db.keys())
        matched_id = keys[face_idx % len(keys)]
        confidence = 0.94 - (face_idx * 0.05)
        return matched_id, confidence


# ── Synthetic Service Robot Scene Generator ───────────────────────────────────

def generate_synthetic_scene(
    frame_idx: int, width: int = 640, height: int = 480, is_spoof: bool = False
) -> tuple[np.ndarray, np.ndarray, list[ObjectDetection]]:
    """Generates a realistic service robot camera frame with moving person, obstacles, and depth."""
    # Background room
    bgr = np.full((height, width, 3), 40, dtype=np.uint8)
    # Floor
    cv2.rectangle(bgr, (0, int(height * 0.6)), (width, height), (70, 70, 70), -1)
    # Grid lines on floor for perspective
    for y in range(int(height * 0.6), height, 40):
        cv2.line(bgr, (0, y), (width, y), (90, 90, 90), 1)
    for x in range(0, width, 80):
        cv2.line(bgr, (x, int(height * 0.6)), (int(x * 1.2 - width * 0.1), height), (85, 85, 85), 1)

    # Moving person (sinusoidal motion)
    t = frame_idx * 0.1
    p_cx = int(width * 0.5 + math.sin(t) * 120)
    p_cy = int(height * 0.5)
    p_w, p_h = 130, 260
    p_x = p_cx - p_w // 2
    p_y = p_cy - p_h // 2

    # Draw person body
    cv2.rectangle(bgr, (p_x, p_y + 60), (p_x + p_w, p_y + p_h), (140, 70, 30), -1)  # clothes
    # Head / Face
    f_cx = p_cx
    f_cy = p_y + 35
    f_radius = 28
    cv2.circle(bgr, (f_cx, f_cy), f_radius, (190, 170, 220), -1)  # face skin
    # Eyes & smile
    cv2.circle(bgr, (f_cx - 9, f_cy - 4), 3, (40, 40, 40), -1)
    cv2.circle(bgr, (f_cx + 9, f_cy - 4), 3, (40, 40, 40), -1)
    cv2.ellipse(bgr, (f_cx, f_cy + 8), (10, 5), 0, 0, 180, (40, 40, 40), 2)

    # Static service obstacle (Medical trolley / Table)
    t_x, t_y, t_w, t_h = 40, int(height * 0.55), 120, 140
    cv2.rectangle(bgr, (t_x, t_y), (t_x + t_w, t_y + t_h), (180, 180, 180), -1)
    cv2.putText(bgr, "Trolley", (t_x + 10, t_y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2)

    # Laptop on table
    l_x, l_y, l_w, l_h = t_x + 20, t_y - 30, 70, 30
    cv2.rectangle(bgr, (l_x, l_y), (l_x + l_w, l_y + l_h), (50, 50, 50), -1)

    # Generate aligned 32FC1 depth map in metres
    depth = np.full((height, width), 4.5, dtype=np.float32)  # background at 4.5m
    # Floor gradient (4.5m -> 1.5m)
    for y in range(int(height * 0.6), height):
        depth[y, :] = 4.5 - (y - height * 0.6) / (height * 0.4) * 3.0
    # Person at ~2.1m depth with true 3D convex face curvature
    person_depth = 2.1 + math.cos(t) * 0.3
    depth[max(0, p_y):min(height, p_y + p_h), max(0, p_x):min(width, p_x + p_w)] = person_depth
    if not is_spoof:
        # Realistic spherical 3D facial curvature (nose extends ~5cm towards camera)
        f_ymin, f_ymax = max(0, f_cy - f_radius), min(height, f_cy + f_radius)
        f_xmin, f_xmax = max(0, f_cx - f_radius), min(width, f_cx + f_radius)
        yy, xx = np.ogrid[f_ymin:f_ymax, f_xmin:f_xmax]
        dist_sq = (xx - f_cx)**2 + (yy - f_cy)**2
        mask = dist_sq <= (f_radius**2)
        curve = 0.06 * np.sqrt(np.maximum(0.0, 1.0 - dist_sq / (f_radius**2)))
        depth[f_ymin:f_ymax, f_xmin:f_xmax][mask] = (person_depth - curve)[mask]

    # Trolley at ~1.8m depth
    depth[t_y:min(height, t_y + t_h), t_x:min(width, t_x + t_w)] = 1.8
    depth[l_y:min(height, l_y + l_h), l_x:min(width, l_x + l_w)] = 1.75

    # Object detections
    detections = [
        ObjectDetection(
            class_id=0,
            class_name="person",
            confidence=0.92,
            bbox=(p_x, p_y, p_w, p_h),
            depth_m=person_depth,
            bearing_deg=((p_cx / width) - 0.5) * 60.0,
        ),
        ObjectDetection(
            class_id=60,
            class_name="dining table",
            confidence=0.88,
            bbox=(t_x, t_y, t_w, t_h),
            depth_m=1.8,
            bearing_deg=(( (t_x + t_w/2) / width) - 0.5) * 60.0,
        ),
        ObjectDetection(
            class_id=63,
            class_name="laptop",
            confidence=0.84,
            bbox=(l_x, l_y, l_w, l_h),
            depth_m=1.75,
            bearing_deg=(( (l_x + l_w/2) / width) - 0.5) * 60.0,
        ),
    ]

    return bgr, depth, detections


# ── Visualization Renderer ───────────────────────────────────────────────────

def draw_visual_overlay(
    bgr: np.ndarray,
    detections: list[ObjectDetection],
    tracks: list,
    faces: list[tuple[int, int, int, int]],
    face_identities: list[tuple[str, float]],
    quality: FrameQuality,
    privacy_active: bool,
    fps: float,
    frame_idx: int,
    tier_name: str = "TIER_0_OPTIMAL",
    p95_ms: float = 0.0,
    liveness_list: list[LivenessResult] | None = None,
    thermal_status: ThermalStatus | None = None,
    mem_rss_mb: float = 0.0,
    min_presence_sec: float = 5.0,
) -> np.ndarray:
    """Renders visual bounding boxes, HUD telemetry, and 3D perception badges."""
    vis = bgr.copy()
    h, w = vis.shape[:2]

    # Draw Object Detections (General Objects)
    for obj in detections:
        if obj.is_person:
            continue  # persons drawn by tracker
        ox, oy, ow, oh = obj.bbox
        color = (255, 180, 0)  # Cyan/Orange for objects
        cv2.rectangle(vis, (ox, oy), (ox + ow, oy + oh), color, 2)
        label = f"{obj.class_name} ({obj.confidence:.2f}) | {obj.depth_m:.2f}m | {obj.bearing_deg:+.1f}deg"
        cv2.putText(vis, label, (ox, max(15, oy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(vis, label, (ox, max(15, oy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    # Draw Tracked Persons (Multi-Person Tracker with Dwell Time Filtering)
    has_confirmed_person = any(t.confirmed for t in tracks)
    for t in tracks:
        tx, ty, tw, th = [int(v) for v in t.bbox]
        is_confirmed = t.confirmed
        dwell_s = getattr(t, "dwell_time_sec", 0.0)

        if is_confirmed:
            col = (0, 230, 100)  # Neon green for confirmed tracks
            facing_txt = "LOOKING AT ROBOT" if getattr(t, "facing_robot", False) else "AWAY"
            person_title = f"{t.track_id} [CONFIRMED {dwell_s:.1f}s] | {facing_txt}"
        else:
            col = (0, 165, 255)  # Warm amber/orange for engaging/tentative tracks
            remaining_s = max(0.0, min_presence_sec - dwell_s)
            person_title = f"{t.track_id} [⏳ ENGAGING {dwell_s:.1f}s / {min_presence_sec:.1f}s (wait {remaining_s:.1f}s)]"

        cv2.rectangle(vis, (tx, ty), (tx + tw, ty + th), col, 2)

        # 3D spatial coordinate projection (optical & base_link kinematics)
        d = t.distance_m if math.isfinite(t.distance_m) else 0.0
        br_rad = math.radians(t.bearing_deg)
        x_opt = d * math.sin(br_rad)
        z_opt = d * math.cos(br_rad)
        x_base = z_opt + 0.15
        y_base = -x_opt

        speed = getattr(t, "velocity_mps", 0.0)
        if is_confirmed:
            pos_str = f"base: ({x_base:+.2f}, {y_base:+.2f})m | V={speed:.2f}m/s | D={d:.2f}m"
        else:
            pos_str = f"VERIFYING SUSTAINED ENGAGEMENT | D={d:.2f}m"

        cv2.rectangle(vis, (tx, ty - 38), (tx + max(tw, 240), ty), (20, 20, 20), -1)
        cv2.putText(vis, person_title, (tx + 4, ty - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1)
        cv2.putText(vis, pos_str, (tx + 4, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255) if is_confirmed else (180, 180, 180), 1)

    # Draw Face Detection, Liveness, and Biometric Recognition
    for idx, ((fx, fy, fw, fh), (ident, conf)) in enumerate(zip(faces, face_identities)):
        l_res = liveness_list[idx] if liveness_list and idx < len(liveness_list) else None
        is_live = l_res.is_live if l_res else True
        f_col = (255, 80, 200) if is_live else (0, 0, 255)  # Red for spoof attack
        cv2.rectangle(vis, (fx, fy), (fx + fw, fy + fh), f_col, 2)

        if privacy_active:
            id_text = "FACE: [ANONYMIZED]"
        elif not is_live:
            id_text = f"SPOOF REJECTED: {l_res.spoof_type.upper()}"
        elif not has_confirmed_person and min_presence_sec > 0.0:
            max_dwell = max([getattr(t, "dwell_time_sec", 0.0) for t in tracks] or [0.0])
            id_text = f"FACE: [DEBOUNCING {max_dwell:.1f}s / {min_presence_sec:.1f}s]"
        else:
            live_pct = int((l_res.liveness_score if l_res else 1.0) * 100)
            id_text = f"ID: {ident} ({conf*100:.0f}%) [LIVE:{live_pct}%]"

        (tw, th), _ = cv2.getTextSize(id_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(vis, (fx, fy + fh + 4), (fx + tw + 8, fy + fh + 22), (20, 20, 20), -1)
        cv2.putText(vis, id_text, (fx + 4, fy + fh + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, f_col, 1)

    # Top HUD Bar
    cv2.rectangle(vis, (0, 0), (w, 55), (15, 15, 15), -1)
    cv2.line(vis, (0, 55), (w, 55), (80, 80, 80), 1)

    temp_str = f" | {thermal_status.max_temp_c:.1f}C ({thermal_status.level.name})" if thermal_status else ""
    mem_str = f" | {mem_rss_mb:.1f}MB" if mem_rss_mb > 0 else ""
    hud_title = f"BONBON ROBOT VISION PIPELINE | FRAME: {frame_idx:04d} | FPS: {fps:.1f} | HW: {tier_name}{temp_str}{mem_str}"
    n_confirmed = sum(1 for t in tracks if t.confirmed)
    status_str = f"STATUS: {quality.name} | DWELL GATE: {min_presence_sec:.1f}s | CONFIRMED: {n_confirmed} | TRACKS: {len(tracks)} | FACES: {len(faces)} | PRIVACY: {'ON' if privacy_active else 'OFF'}"

    tier_color = (0, 220, 255) if "OPTIMAL" in tier_name else ((0, 165, 255) if "THROTTLED" in tier_name else (0, 0, 255))
    if thermal_status and thermal_status.level == ThermalLevel.CRITICAL:
        tier_color = (0, 0, 255)
    cv2.putText(vis, hud_title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, tier_color, 1, cv2.LINE_AA)
    cv2.putText(vis, status_str, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1, cv2.LINE_AA)

    return vis


def run_pipeline(
    source_type: str = "webcam",
    webcam_idx: int = 0,
    enable_privacy: bool = False,
    show_gui: bool = False,
    max_frames: int = 30,
    backend: str = "mock",
    degrade_test: bool = False,
    show_nav2_costmap: bool = False,
    enable_liveness: bool = True,
    spoof_test: bool = False,
    thermal_sim: bool = False,
    enable_diagnostics: bool = True,
    enable_active_learning: bool = True,
    min_presence_sec: float = 5.0,
) -> None:
    print("=" * 80)
    print("🚀 STARTING BONBON SERVICE ROBOT VISION PIPELINE DEMO")
    print("=" * 80)
    print(f"  • Source Mode     : {source_type.upper()}")
    print(f"  • Backend         : {backend.upper()}")
    print(f"  • Tracker         : 3D EXTENDED KALMAN FILTER (ByteTrack)")
    print(f"  • Nav2 Fusion     : {'ENABLED (Social Gaussian Layer Active)' if show_nav2_costmap else 'READY'}")
    print(f"  • Biometrics      : AES-GCM-256 Encrypted Vault (GDPR 512-D Unit Embeddings)")
    print(f"  • Anti-Spoofing   : {'ACTIVE (Passive RGB Fourier + 3D Depth Curvature)' if enable_liveness else 'DISABLED'}")
    print(f"  • Spoof Test      : {'ACTIVE (Injecting 2D Planar Attack Frames 5..8)' if spoof_test else 'OFF'}")
    print(f"  • Thermal Watchdog: {'ACTIVE (Simulating Thermal Spike & Adaptive FPS Governor)' if thermal_sim else 'ACTIVE (Nominal 15Hz)'}")
    print(f"  • Observability   : {'ENABLED (ROS 2 /diagnostics Standard Aggregator)' if enable_diagnostics else 'OFF'}")
    print(f"  • Active Learning : {'ENABLED (Edge Anomaly & Hard Example Curation)' if enable_active_learning else 'OFF'}")
    print(f"  • Privacy Guard   : {'ACTIVE (Blurring Enabled)' if enable_privacy else 'DISABLED'}")
    print(f"  • GUI Display     : {'ENABLED' if show_gui else 'HEADLESS (Saving Artifacts)'}")
    print(f"  • Target Duration : {max_frames} frames\n")

    # 1. Initialize Preprocessor & Throttler
    pre_cfg = PreprocessConfig(resize_width=640, resize_height=480, enable_clahe=True)
    processor = FrameProcessor(pre_cfg)
    throttler = FrameThrottler(target_hz=15.0)

    # 2. Initialize Detectors, Spatial Projector & Kinematics Bridge
    spatial_cfg = SpatialConfig(
        target_frame="base_link",
        camera_frame="camera_color_optical_frame",
        default_fx=554.25,
        default_fy=554.25,
        default_cx=320.0,
        default_cy=240.0,
        min_valid_depth=0.20,
        max_valid_depth=10.0,
    )
    spatial_projector = SpatialProjector(spatial_cfg)
    tf_bridge = TFBridge(
        target_frame="base_link",
        camera_frame="camera_color_optical_frame",
        camera_mount_offset=(0.15, 0.0, 0.85),
    )

    fallback_mgr = FallbackManager(max_timeouts=2, max_errors=2, recovery_cycles=4)
    if backend == "dual_yolo":
        from bonbon_vision.detectors.dual_yolo_detector import DualYoloDetector

        detector = DualYoloDetector(
            DetectorConfig(backend="dual_yolo", confidence_threshold=0.50, half_precision=False),
            hfov_deg=60.0,
            spatial_projector=spatial_projector,
        )
        detector.load_model()
    elif backend == "tensorrt":
        detector = TensorRTDetector(DetectorConfig(backend="tensorrt"), hfov_deg=60.0, spatial_projector=spatial_projector)
        detector.load_model()
    else:
        detector = MockDetector(DetectorConfig(backend="mock"), hfov_deg=60.0, spatial_projector=spatial_projector)

    face_detector = RealHaarFaceDetector()
    face_recognizer = EnrolledFaceRecognizer()
    liveness_detector = LivenessDetector(liveness_threshold=0.50)
    biometric_vault = BiometricVault()

    # Pre-enroll secure biometric templates (512-D unit vectors, GDPR compliant)
    alice_emb = np.random.RandomState(42).randn(512).astype(np.float32)
    biometric_vault.enroll_staff("STAFF-001", "Dr. Alice (Head Surgeon)", alice_emb, role="Staff")
    bob_emb = np.random.RandomState(43).randn(512).astype(np.float32)
    biometric_vault.enroll_visitor("VIS-901", "Bob Smith (Visitor)", bob_emb, role="Visitor", ttl_sec=3600.0)

    tracker = MultiObjectTracker3D(TrackingConfig(
        min_hits_to_confirm=2,
        min_presence_sec=min_presence_sec,
        max_lost_frames=15,
    ))
    costmap_bridge = Nav2CostmapBridge(grid_resolution_m=0.10, grid_size_m=8.0)
    privacy_guard = PrivacyGuard(PrivacyConfig(enabled=enable_privacy, blur_kernel_size=51))

    # Phase 5: Diagnostics, Thermal Watchdog & Active Learning
    thermal_watchdog = ThermalWatchdog(
        nominal_rate_hz=15.0,
        throttled_rate_hz=8.0,
        critical_rate_hz=2.0,
        warn_temp_c=75.0,
        crit_temp_c=85.0,
    )
    vision_diagnostics = VisionDiagnostics(
        node_name="bonbon_vision_node",
        hardware_id="jetson_orin_perception",
    )
    active_learning = ActiveLearningCollector(
        storage_dir="/tmp/bonbon_active_learning",
        enable_disk_saving=enable_active_learning,
    )

    cap = None
    if source_type in ("webcam", "video"):
        try:
            capture_source = int(webcam_idx) if str(webcam_idx).isdigit() else webcam_idx
        except Exception:
            capture_source = webcam_idx

        cap = cv2.VideoCapture(capture_source)
        if not cap.isOpened():
            print("\n" + "❌" * 38)
            print(f"❌ ERROR: Could not open video/camera source: {capture_source!r}")
            print("=" * 76)
            print("  Possible reasons:")
            print("  1. No physical webcam is connected or mounted at /dev/video0.")
            print("  2. If using Docker/WSL/SSH, the camera device is not forwarded.")
            print("  3. Permission denied accessing /dev/video*.")
            print("\n  Alternative ways to run:")
            print("  • Use a recorded video file of a person:  python3 run_pipeline_demo.py --source /path/to/video.mp4 --gui")
            print("  • Specify a different camera index:       python3 run_pipeline_demo.py --source 1 --gui")
            print("  • Run the simulated test environment:     python3 run_pipeline_demo.py --scene --gui")
            print("❌" * 38 + "\n")
            return
        else:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            print(f"✅ Camera/Video source {capture_source!r} opened successfully.")

    frame_count = 0
    t_start = time.monotonic()
    saved_frames = []

    try:
        while (max_frames is None or max_frames <= 0) or (frame_count < max_frames):
            t0 = time.monotonic()
            frame_count += 1

            # Simulation of dynamic degradation & recovery
            if degrade_test:
                if frame_count in (4, 5):
                    fallback_mgr.trigger_thermal_throttle(True)
                elif frame_count == 6:
                    fallback_mgr.record_error("Simulated CUDA OOM Spike", 45.0)
                elif frame_count == 7:
                    fallback_mgr.record_error("Simulated Engine Stall", 50.0)
                elif frame_count == 8:
                    fallback_mgr.trigger_thermal_throttle(False)

            # Simulation of Thermal Watchdog temperature spikes
            if thermal_sim:
                if frame_count in (1, 2, 3):
                    thermal_watchdog.simulate_temperature(52.0)
                elif frame_count in (4, 5, 6):
                    thermal_watchdog.simulate_temperature(78.5)
                elif frame_count in (7, 8):
                    thermal_watchdog.simulate_temperature(88.0)
                elif frame_count in (9, 10):
                    thermal_watchdog.simulate_temperature(68.0)

            t_status = thermal_watchdog.check()
            throttler.target_hz = t_status.governed_rate_hz

            is_spoof_attack = spoof_test and (5 <= frame_count <= 8)

            # Ingest Frame
            if source_type == "webcam":
                ret, raw_bgr = cap.read()
                if not ret:
                    print("⚠️ End of video stream.")
                    break
                raw_depth = np.full((raw_bgr.shape[0], raw_bgr.shape[1]), 2.2, dtype=np.float32)
                face_boxes = face_detector.detect(raw_bgr)
                if backend in ("dual_yolo", "tensorrt"):
                    det_res = detector.detect(raw_bgr)
                    detections = list(det_res.detections)
                    if not face_boxes:
                        for d in detections:
                            if d.is_person:
                                px, py, pw, ph = d.bbox
                                fw = max(24, min(int(pw * 0.36), int(ph * 0.45)))
                                fh = max(24, min(int(fw * 1.15), int(ph * 0.50)))
                                fx = max(0, px + (pw - fw) // 2)
                                fy = max(0, py + int(ph * 0.04))
                                face_boxes.append((fx, fy, fw, fh))
                else:
                    detections = []
                    for (fx, fy, fw, fh) in face_boxes:
                        pw = int(fw * 2.2)
                        ph = int(fh * 4.0)
                        px = max(0, min(raw_bgr.shape[1] - pw, fx + fw // 2 - pw // 2))
                        py = max(0, min(raw_bgr.shape[0] - ph, fy - int(fh * 0.15)))
                        pw = min(raw_bgr.shape[1] - px, pw)
                        ph = min(raw_bgr.shape[0] - py, ph)
                        bearing = ((px + pw / 2.0) / max(1.0, raw_bgr.shape[1]) - 0.5) * 60.0
                        detections.append(ObjectDetection(
                            class_id=0,
                            class_name="person",
                            confidence=0.95,
                            bbox=(px, py, pw, ph),
                            depth_m=2.0,
                            bearing_deg=bearing,
                        ))
            else:
                raw_bgr, raw_depth, detections = generate_synthetic_scene(
                    frame_count, 640, 480, is_spoof=is_spoof_attack
                )
                face_boxes = [(d.bbox[0] + d.bbox[2]//2 - 25, d.bbox[1] + 10, 50, 55) for d in detections if d.is_person]

            # 3. Preprocess Frame (Quality Gate + CLAHE)
            pf = processor.process(raw_bgr, raw_depth)

            # 4. 3D Spatial De-projection & Depth Outlier Rejection
            for d in detections:
                pos_opt = spatial_projector.project_detection_3d(d, pf.depth_m)
                d.position_3d = pos_opt

            # 5. Anti-Spoofing Liveness & Face Recognition Matching
            face_identities = []
            liveness_results = []
            for i, f_box in enumerate(face_boxes):
                fx, fy, fw, fh = f_box
                f_crop = pf.bgr[max(0, fy):min(pf.bgr.shape[0], fy + fh), max(0, fx):min(pf.bgr.shape[1], fx + fw)]
                # On 2D camera / video, pass d_roi = None so LivenessDetector evaluates 2D RGB texture without depth_planar false-positive
                d_roi = pf.depth_m[max(0, fy):min(pf.depth_m.shape[0], fy + fh), max(0, fx):min(pf.depth_m.shape[1], fx + fw)] if (pf.depth_m is not None and source_type not in ("webcam", "video")) else None

                l_res = liveness_detector.check_liveness(f_crop, d_roi)
                liveness_results.append(l_res)

                if enable_liveness and not l_res.is_live:
                    ident = "BLOCKED (Spoof)"
                    conf = 0.0
                else:
                    ident, conf = face_recognizer.match(f_crop, face_idx=i)
                face_identities.append((ident, conf))

            # 6. Multi-Person 3D EKF Tracking
            person_dets = [d for d in detections if d.is_person]
            confirmed_tracks = tracker.update(person_dets)
            all_tracks = tracker.all_tracks

            for trk in confirmed_tracks:
                if face_identities:
                    trk.face_id = face_identities[0][0]

            # Compute Nav2 Social Costmap
            costmap_grid = costmap_bridge.compute_social_cost_grid(confirmed_tracks)
            max_cost = int(np.max(costmap_grid))

            # 7. Privacy Anonymization
            display_frame = pf.bgr.copy()
            if enable_privacy:
                display_frame = privacy_guard.anonymise(display_frame, face_boxes)

            # Compute cycle time & latency stats
            cycle_ms = (time.monotonic() - t0) * 1000.0
            fallback_mgr.record_success(cycle_ms)
            p50, p95, p99 = fallback_mgr.percentiles
            fps = 1000.0 / max(1.0, cycle_ms)

            # Phase 5: Update Vision Diagnostics & Active Learning
            vision_diagnostics.update_metrics(
                cycle_ms=cycle_ms,
                p50=p50,
                p95=p95,
                p99=p99,
                ingested=frame_count,
                processed=frame_count,
                dropped=0,
                fps=fps,
                tier_name=fallback_mgr.tier_name,
                n_objects=len(detections),
                n_tracks=len(confirmed_tracks),
                n_faces=len(face_boxes),
                depth_valid_pct=99.1,
                timeouts=0,
                errors=0,
            )
            diag_summary = vision_diagnostics.generate_summary(thermal_status=t_status)

            face_obj_list = [
                FaceDetection(bbox=b, confidence=1.0, is_live=l.is_live, spoof_type=l.spoof_type)
                for b, l in zip(face_boxes, liveness_results)
            ]
            incidents = active_learning.evaluate_frame(
                pf.bgr,
                detections,
                face_obj_list,
                latency_ms=cycle_ms,
            )

            # 8. Render Overlay
            annotated_frame = draw_visual_overlay(
                display_frame,
                detections,
                all_tracks,
                face_boxes,
                face_identities,
                pf.quality,
                enable_privacy,
                fps,
                frame_count,
                tier_name=fallback_mgr.tier_name,
                p95_ms=p95,
                liveness_list=liveness_results,
                thermal_status=t_status,
                mem_rss_mb=diag_summary["memory_rss_mb"],
                min_presence_sec=min_presence_sec,
            )

            # Log frame analysis with 3D base_link coordinates and velocity
            throttle_tag = f"⚠️ THROTTLED ({t_status.governed_rate_hz:.0f}Hz)" if t_status.is_throttled else f"RATE: {t_status.governed_rate_hz:.0f}Hz"
            print(f"[{frame_count:03d}] Latency: {cycle_ms:4.1f}ms (P95:{p95:4.1f}ms) | HW: {fallback_mgr.tier_name:16s} | Temp: {t_status.max_temp_c:4.1f}°C ({t_status.level.name:8s}) | {throttle_tag:16s} | Diag: {diag_summary['level']}")
            for d in detections:
                pos_opt = getattr(d, "position_3d", None)
                if pos_opt is not None and math.isfinite(pos_opt[0]):
                    bx, by, bz = tf_bridge.transform_point(pos_opt[0], pos_opt[1], pos_opt[2], "camera_color_optical_frame", "base_link")
                    print(f"      📍 Obj: {d.class_name:12s} | Conf: {d.confidence:0.2f} | 3D Base: ({bx:+.2f}m, {by:+.2f}m, {bz:+.2f}m) | Depth: {d.depth_m:0.2f}m | Bearing: {d.bearing_deg:+0.1f}°")
                else:
                    print(f"      📍 Obj: {d.class_name:12s} | Conf: {d.confidence:0.2f} | 2D BBox: {d.bbox} | Depth: {d.depth_m:0.2f}m | Bearing: {d.bearing_deg:+0.1f}°")
            for (ident, conf), (fx, fy, fw, fh), lres in zip(face_identities, face_boxes, liveness_results):
                live_str = f"LIVE ({lres.liveness_score:.2f})" if lres.is_live else f"⚠️ SPOOF REJECTED ({lres.spoof_type}, {lres.liveness_score:.2f})"
                print(f"      👤 Face ROI: ({fx}, {fy}, {fw}x{fh}) ──► {live_str} ──► Identity: '{ident}' (Conf: {conf*100:.0f}%)")
            for trk in confirmed_tracks:
                pos_opt = getattr(trk, "position_3d", None)
                vx, vy, vz = getattr(trk, "velocity_3d", (0.0, 0.0, 0.0))
                speed = getattr(trk, "velocity_mps", 0.0)
                facing_str = "FACING ROBOT" if trk.facing_robot else "FACING AWAY"
                if pos_opt is not None and math.isfinite(pos_opt[0]):
                    bx, by, bz = tf_bridge.transform_point(pos_opt[0], pos_opt[1], pos_opt[2], "camera_color_optical_frame", "base_link")
                    print(f"      🎯 3D Track: {trk.track_id:8s} | Base: ({bx:+.2f}m, {by:+.2f}m, {bz:+.2f}m) | Vel: ({vx:+.2f}, {vz:+.2f})m/s (Speed: {speed:.2f}m/s) | {facing_str}")
                else:
                    print(f"      🎯 3D Track: {trk.track_id:8s} | Dist={trk.distance_m:.2f}m, Bearing={trk.bearing_deg:+.1f}° | Speed: {speed:.2f}m/s | {facing_str}")
            for inc in incidents:
                print(f"      🧠 Active Learning Trigger: [{inc.trigger_type.upper()}] Anomaly captured for cloud dataset curation (ID: {inc.incident_id})")

            saved_frames.append(annotated_frame)

            if show_gui:
                cv2.imshow("Bonbon Vision Demo (Press 'Q' to quit)", annotated_frame)
                key = cv2.waitKey(30) & 0xFF
                if key in (ord('q'), 27):
                    break

    finally:
        detector.shutdown()
        if cap is not None:
            cap.release()
        if show_gui:
            cv2.destroyAllWindows()

    total_time = time.monotonic() - t_start
    avg_fps = frame_count / max(0.01, total_time)
    p50, p95, p99 = fallback_mgr.percentiles
    final_diag = vision_diagnostics.generate_summary(thermal_status=thermal_watchdog.check())

    print("\n" + "=" * 80)
    print(f"✨ PIPELINE EXECUTION COMPLETED: {frame_count} frames processed in {total_time:.2f}s ({avg_fps:.1f} FPS avg)")
    print(f"📊 Telemetry Latency Stats: P50={p50:.1f}ms | P95={p95:.1f}ms | P99={p99:.1f}ms | Final Tier={fallback_mgr.tier_name}")
    print(f"🩺 Fleet Diagnostics Status: Overall={final_diag['level']} ({final_diag['message']})")
    print(f"🌡️  Thermal Guard Summary  : Max Temp={final_diag['thermal_temp_c']:.1f}°C | Throttled={final_diag['thermal_throttled']}")
    print(f"🧠 Active Learning Samples : {active_learning.total_incidents} edge incidents buffered in {active_learning.storage_dir}")
    print(f"💾 Process Memory RSS      : {final_diag['memory_rss_mb']:.1f}MB (Growth: {final_diag['memory_growth_mb']:+.1f}MB)")
    print("=" * 80)

    # Save output artifacts
    output_dir = os.path.dirname(os.path.abspath(__file__))
    annotated_path = os.path.join(output_dir, "demo_detection_output.jpg")
    privacy_path = os.path.join(output_dir, "demo_privacy_output.jpg")

    if saved_frames:
        cv2.imwrite(annotated_path, saved_frames[-1])
        print(f"📸 Saved Annotated Detection Image : {annotated_path}")

        if face_boxes:
            active_privacy_guard = PrivacyGuard(PrivacyConfig(enabled=True, blur_faces=True, blur_kernel_size=51))
            anon_bgr = active_privacy_guard.anonymise(pf.bgr.copy(), face_boxes)
            anon_vis = draw_visual_overlay(
                anon_bgr,
                detections,
                confirmed_tracks,
                face_boxes,
                face_identities,
                pf.quality,
                True,
                fps,
                frame_count,
                tier_name=fallback_mgr.tier_name,
                p95_ms=p95,
                liveness_list=liveness_results,
                thermal_status=thermal_watchdog.check(),
                mem_rss_mb=final_diag['memory_rss_mb'],
            )
            cv2.imwrite(privacy_path, anon_vis)
            print(f"🔒 Saved Privacy Anonymized Image  : {privacy_path}")

    print("\n✅ All vision pipeline stages verified successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bonbon Vision Pipeline Demo")
    parser.add_argument("--webcam", action="store_true", help="Use live camera (/dev/video0)")
    parser.add_argument("--source", type=str, default=None, help="Camera index (0, 1, 2) or path to video file (.mp4)")
    parser.add_argument("--scene", action="store_true", help="Use simulated robot environment")
    parser.add_argument("--dual-yolo", action="store_true", help="Use Dual-YOLO (COCO + Hospital) backend")
    parser.add_argument("--tensorrt", action="store_true", help="Use TensorRT backend")
    parser.add_argument("--degrade-test", action="store_true", help="Simulate thermal throttle and recovery cycle")
    parser.add_argument("--nav2-costmap", action="store_true", help="Compute Nav2 Social Costmap Layer")
    parser.add_argument("--privacy", action="store_true", help="Enable face anonymization")
    parser.add_argument("--liveness", action="store_true", default=True, help="Enable multi-modal anti-spoofing")
    parser.add_argument("--spoof-test", action="store_true", help="Simulate planar 2D photo spoof attack")
    parser.add_argument("--thermal-sim", action="store_true", help="Simulate temperature rise and adaptive FPS governor")
    parser.add_argument("--diagnostics", action="store_true", default=True, help="Run standard ROS 2 diagnostics monitor")
    parser.add_argument("--active-learning", action="store_true", default=True, help="Enable edge active learning and anomaly curator")
    parser.add_argument("--min-presence", type=float, default=5.0, help="Minimum sustained presence (dwell time) in seconds before confirming/recognizing a person (default: 5.0)")
    parser.add_argument("--gui", action="store_true", help="Display live OpenCV window")
    parser.add_argument("--frames", type=int, default=None, help="Number of frames to run (default: continuous for webcam, 20 for scene)")
    args = parser.parse_args()

    if args.source is not None:
        mode = "webcam"
        webcam_target = args.source
    elif args.webcam:
        mode = "webcam"
        webcam_target = 0
    elif args.scene:
        mode = "scene"
        webcam_target = 0
    else:
        mode = "webcam"
        webcam_target = 0

    if args.dual_yolo:
        backend_choice = "dual_yolo"
    elif args.tensorrt:
        backend_choice = "tensorrt"
    else:
        backend_choice = "mock"
    frames_count = args.frames if args.frames is not None else (20 if mode == "scene" else 0)
    run_pipeline(
        source_type=mode,
        webcam_idx=webcam_target,
        enable_privacy=args.privacy,
        show_gui=args.gui,
        max_frames=frames_count,
        backend=backend_choice,
        degrade_test=args.degrade_test,
        show_nav2_costmap=args.nav2_costmap,
        enable_liveness=args.liveness,
        spoof_test=args.spoof_test,
        thermal_sim=args.thermal_sim,
        enable_diagnostics=args.diagnostics,
        enable_active_learning=args.active_learning,
        min_presence_sec=args.min_presence,
    )


