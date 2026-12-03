"""HW5 SLAM Integration Node & Engine (HW3 EKF-SLAM + HW4 Visual Perception).

Combines:
- HW3 EkfSlam, VisualMotionEstimator, CameraExtrinsics (robot_testing/hw3_ekf_slam.py)
- HW4 multi-family tag normalization, quality gates, and PnP map geometry
  (robot_testing/hw4_localization.py, robot_testing/hw2_localization.py)

Key design guarantees:
1. Single authoritative robot pose estimate from EKF-SLAM.
2. Landmarks keyed by (normalized_family, tag_id) for 36h11 AprilTag tracking.
3. Supports both:
   - surveyed=false (placeholder config): starts at configured workspace center
     and dynamically discovers/refines landmarks with EKF-SLAM.
   - surveyed=true (measured tag map): initializes global robot pose from HW4
     PnP consensus and preloads surveyed landmarks into EKF-SLAM, continuously
     refining pose and landmarks via Kalman updates.
4. Publishes /robot_pose ONLY on accepted visual SLAM updates (so freshness
   accurately reflects visual AprilTag feedback), while publishing /hw5/slam_pose
   (with covariance), /hw5/slam_status, /hw5/landmarks, and /hw5/trajectory.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from robot_testing.hw2_localization import (
    Detection,
    Landmark,
    LandmarkMap,
    LocalizationError,
    Observation,
    Quality,
    angle_distance,
    quaternion_transform,
    rotation,
    transform,
)
from robot_testing.hw3_ekf_slam import (
    CameraExtrinsics,
    EkfSlam,
    LandmarkEstimate,
    RobotPoseEstimate,
    VisualMotionEstimator,
    euler_to_rotation_matrix,
    invert_transform,
    make_transform,
    quaternion_to_rotation_matrix,
    wrap_angle,
)
from robot_testing.hw4_localization import normalize_family


@dataclass
class DetectionInput:
    """Single AprilTag detection paired with its TF transform camera -> tag."""
    family: str
    tag_id: int
    hamming: int
    decision_margin: float
    t_cam_tag: np.ndarray


@dataclass
class SlamUpdateResult:
    """Summary of processing one camera detection frame in HW5SlamEngine."""
    stamp_s: float
    accepted_keys: List[Tuple[str, int]]
    rejected_reasons: List[str]
    pose: RobotPoseEstimate
    pose_initialized: bool
    visual_updated: bool
    detections_summary: List[dict]


def format_tag_key(key: Tuple[str, int]) -> str:
    return f"{key[0]}:{key[1]}"


class HW5SlamEngine:
    """Pure-Python EKF-SLAM engine integrating HW3 SLAM and HW4 visual quality gates."""

    def __init__(
        self,
        landmarks_config_path: Optional[str] = None,
        start_pose_cm: Tuple[float, float, float] = (150.0, 150.0, math.pi / 2.0),
        camera_offset_from_center_m: float = 0.095,
        motion_prediction_source: str = "cmd_vel",
        use_cmd_vel_fallback: bool = True,
        use_known_start_pose: bool = True,
        surveyed_landmark_sigma_m: float = 0.05,
        vo_process_noise: Tuple[float, float, float] = (0.03, 0.03, 0.04),
        cmd_process_noise: Tuple[float, float, float] = (0.15, 0.05, 0.20),
        base_measurement_noise: Tuple[float, float] = (0.05, 0.05),
        range_scale_dist_m: float = 2.0,
        mahalanobis_gate: float = 35.0,
        override_start_pose: bool = False,
    ):
        self.config_data = self._load_config(landmarks_config_path)
        self.surveyed = bool(self.config_data.get("surveyed", False))
        self.map_frame = str(self.config_data.get("map_frame", "map")).lstrip("/")
        self.camera_frame = str(self.config_data.get("camera_frame", "camera_frame")).lstrip("/")
        self.quality = Quality(**self.config_data.get("quality", {}))

        mount = self.config_data.get("camera_mount", {})
        self.extrinsics = CameraExtrinsics(
            x_m=float(mount.get("x_m", 0.0)),
            y_m=float(mount.get("y_m", 0.0)),
            z_m=float(mount.get("z_m", 0.2)),
            roll_deg=float(mount.get("roll_deg", 0.0)),
            pitch_deg=float(mount.get("pitch_deg", 0.0)),
            yaw_deg=float(mount.get("yaw_deg", 0.0)),
        )

        self.override_start_pose = bool(override_start_pose)
        init_cfg = {} if self.override_start_pose else self.config_data.get("initial_robot_pose_cm", {})
        init_x_m = float(init_cfg.get("x_cm", start_pose_cm[0])) / 100.0
        init_y_m = float(init_cfg.get("y_cm", start_pose_cm[1])) / 100.0
        if "yaw_deg" in init_cfg:
            init_yaw_rad = math.radians(float(init_cfg["yaw_deg"]))
        else:
            init_yaw_rad = float(start_pose_cm[2])

        self.configured_start_pose = (init_x_m, init_y_m, wrap_angle(init_yaw_rad))
        self.camera_offset_from_center_m = float(camera_offset_from_center_m)
        self.motion_prediction_source = motion_prediction_source
        self.use_cmd_vel_fallback = use_cmd_vel_fallback
        self.use_known_start_pose = bool(use_known_start_pose)
        self.surveyed_landmark_sigma_m = float(surveyed_landmark_sigma_m)

        self.surveyed_landmarks: Dict[Tuple[str, int], Landmark] = {}
        self.configured_landmarks_meta: List[dict] = list(self.config_data.get("landmarks", []))
        self._parse_surveyed_landmarks()

        if not self.surveyed:
            initial_sigma = (0.02, 0.02, 0.03)
        elif self.use_known_start_pose:
            initial_sigma = (0.04, 0.04, 0.08)
        else:
            initial_sigma = (0.30, 0.30, 0.50)
        self.ekf = EkfSlam(
            initial_robot_pose=self.configured_start_pose,
            initial_robot_sigma=initial_sigma,
            vo_process_noise=vo_process_noise,
            cmd_process_noise=cmd_process_noise,
            base_measurement_noise=base_measurement_noise,
            range_scale_dist_m=range_scale_dist_m,
            mahalanobis_gate=mahalanobis_gate,
        )
        self.vo_estimator = VisualMotionEstimator(extrinsics=self.extrinsics)

        if self.surveyed:
            for key, lm in self.surveyed_landmarks.items():
                self.ekf.preload_landmark(
                    key,
                    float(lm.map_transform[0, 3]),
                    float(lm.map_transform[1, 3]),
                    sigma_m=self.surveyed_landmark_sigma_m,
                )
            self.pose_initialized = self.use_known_start_pose
        else:
            self.pose_initialized = True

        self.last_visual_update_monotonic: float = 0.0
        self.last_vo_time: float = 0.0
        self.consecutive_gate_rejections: int = 0
        self.total_visual_updates: int = 0
        self.trajectory_history: List[dict] = []

    @staticmethod
    def _load_config(path: Optional[str]) -> dict:
        if path and Path(path).exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {
            "surveyed": False,
            "map_frame": "map",
            "camera_frame": "camera_frame",
            "initial_robot_pose_cm": {"x_cm": 150.0, "y_cm": 150.0, "yaw_deg": 90.0},
            "camera_mount": {"x_m": 0.0, "y_m": 0.0, "z_m": 0.2, "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 0.0},
            "quality": {},
            "landmarks": [],
        }

    def _parse_surveyed_landmarks(self):
        if not self.surveyed:
            return
        for item in self.configured_landmarks_meta:
            tag_id = int(item["id"])
            norm_fam = normalize_family(str(item["family"]))
            key = (norm_fam, tag_id)
            frame = str(item.get("frame", f"tag{norm_fam}:{tag_id}"))
            xyz = [float(item["x_m"]), float(item["y_m"]), float(item.get("z_m", 0.15))]
            facing = math.radians(float(item["facing_deg"]))
            s, c = math.sin(facing), math.cos(facing)
            axes = np.array([[-s, 0.0, c], [c, 0.0, s], [0.0, 1.0, 0.0]], dtype=float)
            self.surveyed_landmarks[key] = Landmark(tag_id, norm_fam, frame, transform(axes, xyz))

    @property
    def robot_pose(self) -> RobotPoseEstimate:
        return self.ekf.robot_pose

    @property
    def observed_landmarks_count(self) -> int:
        return sum(1 for c in self.ekf.landmark_obs_counts.values() if c > 0)

    def pose_uncertainty(self) -> Tuple[float, float]:
        p = self.ekf.P
        sigma_pos = math.sqrt(max(0.0, float(p[0, 0])) + max(0.0, float(p[1, 1])))
        sigma_theta = math.sqrt(max(0.0, float(p[2, 2])))
        return sigma_pos, sigma_theta

    def predict_cmd_vel(self, v_mps: float, omega_radps: float, dt_s: float):
        if not self.pose_initialized or dt_s <= 0.0:
            return
        if self.motion_prediction_source == "cmd_vel" or self.use_cmd_vel_fallback:
            theta_before = float(self.ekf.mu[2])
            self.ekf.predict_commanded_velocity(v_mps, omega_radps, dt_s)
            # Account for front-edge camera lever arm when pivoting in place around wheel axle center
            if abs(v_mps) < 1e-5 and abs(omega_radps) > 1e-4 and self.camera_offset_from_center_m > 0.0:
                theta_after = float(self.ekf.mu[2])
                d = self.camera_offset_from_center_m
                self.ekf.mu[0] += d * (math.cos(theta_after) - math.cos(theta_before))
                self.ekf.mu[1] += d * (math.sin(theta_after) - math.sin(theta_before))

    def _estimate_surveyed_pnp_pose(
        self,
        valid_candidates: List[Tuple[Tuple[str, int], np.ndarray, float]],
    ) -> Optional[Tuple[float, float, float]]:
        """Use HW4 consensus PnP geometry to estimate global pose from surveyed tags."""
        if not self.surveyed_landmarks:
            return None
        pnp_candidates = []
        for key, t_cam_tag, margin in valid_candidates:
            lm = self.surveyed_landmarks.get(key)
            if lm is None:
                continue
            distance = float(np.linalg.norm(t_cam_tag[:3, 3]))
            base = lm.map_transform @ invert_transform(t_cam_tag) @ self.extrinsics.t_cam_base
            tilt = math.acos(float(np.clip(base[2, 2], -1.0, 1.0)))
            height_err = abs(float(base[2, 3]))
            if (
                not np.isfinite(base).all()
                or height_err > self.quality.max_height_error_m
                or tilt > math.radians(self.quality.max_tilt_deg)
            ):
                continue
            yaw = math.atan2(float(base[1, 0]), float(base[0, 0]))
            weight = max(1.0, min(margin, 100.0)) / (1.0 + distance * distance)
            pnp_candidates.append((key, float(base[0, 3]), float(base[1, 3]), yaw, weight))

        if not pnp_candidates:
            return None

        def agree(a, b) -> bool:
            return (
                math.hypot(a[1] - b[1], a[2] - b[2]) <= self.quality.max_disagreement_m
                and angle_distance(a[3], b[3]) <= math.radians(self.quality.max_disagreement_deg)
            )

        groups = [[other for other in pnp_candidates if agree(anchor, other)] for anchor in pnp_candidates]
        inliers = max(groups, key=len)
        if len(inliers) <= len(pnp_candidates) // 2:
            return None

        vals = np.array([c[1:] for c in inliers], dtype=float)
        weights = vals[:, 3]
        x = float(np.average(vals[:, 0], weights=weights))
        y = float(np.average(vals[:, 1], weights=weights))
        sin_y = float(np.average(np.sin(vals[:, 2]), weights=weights))
        cos_y = float(np.average(np.cos(vals[:, 2]), weights=weights))
        return x, y, wrap_angle(math.atan2(sin_y, cos_y))

    def process_detections(
        self,
        detections: List[DetectionInput],
        stamp_s: float,
        monotonic_now_s: Optional[float] = None,
    ) -> SlamUpdateResult:
        """Apply HW4 quality gates and update HW3 EKF-SLAM with observations."""
        now_mono = time.monotonic() if monotonic_now_s is None else float(monotonic_now_s)
        valid_candidates: List[Tuple[Tuple[str, int], np.ndarray, float]] = []
        t_base_tags: Dict[Tuple[str, int], np.ndarray] = {}
        margins: Dict[Tuple[str, int], float] = {}
        rejected_reasons: List[str] = []
        seen = set()

        for det in detections:
            norm_fam = normalize_family(det.family)
            key = (norm_fam, int(det.tag_id))
            if key in seen:
                continue
            seen.add(key)

            if not math.isfinite(det.decision_margin) or det.decision_margin < self.quality.min_decision_margin:
                rejected_reasons.append(f"{format_tag_key(key)} low margin ({det.decision_margin:.1f})")
                continue
            if not 0 <= det.hamming <= self.quality.max_hamming:
                rejected_reasons.append(f"{format_tag_key(key)} high hamming ({det.hamming})")
                continue

            t_cam_tag = det.t_cam_tag
            if not np.isfinite(t_cam_tag).all():
                rejected_reasons.append(f"{format_tag_key(key)} non-finite TF")
                continue

            dist = float(np.linalg.norm(t_cam_tag[:3, 3]))
            if not (0.0 < dist <= self.quality.max_tag_distance_m) or t_cam_tag[2, 3] <= 0.0:
                rejected_reasons.append(f"{format_tag_key(key)} invalid range/depth ({dist:.2f}m)")
                continue

            t_base_tag = self.extrinsics.camera_to_base_transform(t_cam_tag)
            if self.surveyed and key in self.surveyed_landmarks:
                lm = self.surveyed_landmarks[key]
                base = lm.map_transform @ invert_transform(t_cam_tag) @ self.extrinsics.t_cam_base
                tilt = math.acos(float(np.clip(base[2, 2], -1.0, 1.0)))
                height_err = abs(float(base[2, 3]))
            else:
                # Relative vertical tag geometry check when map is unsurveyed
                height_err = abs(float(t_base_tag[2, 3]))
                nz = abs(float(t_base_tag[2, 2]))
                tilt = math.asin(float(np.clip(nz, 0.0, 1.0)))

            if height_err > self.quality.max_height_error_m:
                rejected_reasons.append(f"{format_tag_key(key)} height_err ({height_err:.2f}m)")
                continue
            if tilt > math.radians(self.quality.max_tilt_deg):
                rejected_reasons.append(f"{format_tag_key(key)} tilt ({math.degrees(tilt):.1f}deg)")
                continue

            valid_candidates.append((key, t_cam_tag, det.decision_margin))
            t_base_tags[key] = t_base_tag
            margins[key] = float(det.decision_margin)

        # Initialize global pose from surveyed PnP consensus on first valid observation
        if not self.pose_initialized and self.surveyed and valid_candidates:
            pnp_pose = self._estimate_surveyed_pnp_pose(valid_candidates)
            if pnp_pose is not None:
                self.ekf.set_robot_pose(*pnp_pose, sigma=(0.10, 0.10, 0.15))
                self.pose_initialized = True

        accepted_keys: List[Tuple[str, int]] = []
        detections_summary: List[dict] = []

        if self.pose_initialized and valid_candidates:
            if self.motion_prediction_source == "visual_odometry":
                vo = self.vo_estimator.estimate_motion(t_base_tags, stamp_s, margins=margins)
                if vo.valid:
                    self.ekf.predict_visual_odometry(vo.dx, vo.dy, vo.dtheta, vo.covariance)
                    self.last_vo_time = now_mono

            gate_rejected = 0
            for key, t_cam_tag, margin in valid_candidates:
                x_rel, y_rel, _ = self.extrinsics.landmark_in_base_2d(t_cam_tag)
                r_meas = math.hypot(x_rel, y_rel)
                b_deg = math.degrees(math.atan2(y_rel, x_rel))
                ok = self.ekf.update_landmark(key, x_rel, y_rel)
                if ok:
                    accepted_keys.append(key)
                else:
                    gate_rejected += 1
                    rejected_reasons.append(f"{format_tag_key(key)} Mahalanobis gate")
                detections_summary.append({
                    "timestamp_s": stamp_s,
                    "family": key[0],
                    "tag_id": key[1],
                    "range_m": r_meas,
                    "bearing_deg": b_deg,
                    "x_rel_m": x_rel,
                    "y_rel_m": y_rel,
                    "decision_margin": margin,
                    "accepted": ok,
                })

            if accepted_keys:
                self.consecutive_gate_rejections = 0
                self.last_visual_update_monotonic = now_mono
                self.total_visual_updates += 1
            elif gate_rejected > 0:
                self.consecutive_gate_rejections += 1
                # If surveyed map is available and consecutive frames fail gating (e.g. post-slip),
                # re-anchor robot pose via HW4 PnP consensus and update again.
                if self.surveyed and self.consecutive_gate_rejections >= 5:
                    pnp_pose = self._estimate_surveyed_pnp_pose(valid_candidates)
                    if pnp_pose is not None:
                        self.ekf.set_robot_pose(*pnp_pose, sigma=(0.12, 0.12, 0.18))
                        self.consecutive_gate_rejections = 0
                        for key, t_cam_tag, _ in valid_candidates:
                            x_rel, y_rel, _ = self.extrinsics.landmark_in_base_2d(t_cam_tag)
                            if self.ekf.update_landmark(key, x_rel, y_rel):
                                accepted_keys.append(key)
                        if accepted_keys:
                            self.last_visual_update_monotonic = now_mono
                            self.total_visual_updates += 1

        pose = self.ekf.robot_pose
        sigma_pos, sigma_theta = self.pose_uncertainty()
        if self.pose_initialized:
            self.trajectory_history.append({
                "timestamp_s": stamp_s,
                "x_m": pose.x,
                "y_m": pose.y,
                "theta_rad": pose.theta,
                "sigma_x_m": math.sqrt(max(0.0, float(pose.covariance[0, 0]))),
                "sigma_y_m": math.sqrt(max(0.0, float(pose.covariance[1, 1]))),
                "sigma_theta_rad": sigma_theta,
                "sigma_pos_m": sigma_pos,
            })

        return SlamUpdateResult(
            stamp_s=stamp_s,
            accepted_keys=accepted_keys,
            rejected_reasons=rejected_reasons,
            pose=pose,
            pose_initialized=self.pose_initialized,
            visual_updated=bool(accepted_keys),
            detections_summary=detections_summary,
        )

    def get_landmarks_snapshot(self) -> Dict[str, dict]:
        out: Dict[str, dict] = {}
        for key, idx in self.ekf.landmarks.items():
            obs_count = self.ekf.landmark_obs_counts.get(key, 0)
            if not self.surveyed and obs_count == 0:
                continue
            fam, tid = key
            out[format_tag_key(key)] = {
                "family": fam,
                "tag_id": int(tid),
                "x_m": float(self.ekf.mu[idx]),
                "y_m": float(self.ekf.mu[idx + 1]),
                "sigma_x_m": math.sqrt(max(0.0, float(self.ekf.P[idx, idx]))),
                "sigma_y_m": math.sqrt(max(0.0, float(self.ekf.P[idx + 1, idx + 1]))),
                "cov_xy": float(self.ekf.P[idx, idx + 1]),
                "observations": int(obs_count),
            }
        return out


# =============================================================================
# ROS 2 Node Wrapper
# =============================================================================

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from apriltag_msgs.msg import AprilTagDetectionArray
    from geometry_msgs.msg import (
        Point,
        PoseStamped,
        PoseWithCovarianceStamped,
        TransformStamped,
        Twist,
    )
    from nav_msgs.msg import Path as NavPath
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
    from visualization_msgs.msg import Marker, MarkerArray
    HAS_ROS2 = True
except ImportError:
    HAS_ROS2 = False
    Node = object
    AprilTagDetectionArray = Point = PoseStamped = PoseWithCovarianceStamped = TransformStamped = Twist = NavPath = String = Marker = MarkerArray = object


class HW5SlamNode(Node):
    """ROS 2 Node executing HW3 EKF-SLAM with HW4 AprilTag perception and TF handling."""

    def __init__(self):
        super().__init__("hw5_slam")

        default_landmarks = self._resolve_default_landmarks()
        self.declare_parameter("landmarks_file", default_landmarks)
        self.declare_parameter("workspace.start_x_cm", 150.0)
        self.declare_parameter("workspace.start_y_cm", 150.0)
        self.declare_parameter("workspace.start_yaw_deg", 90.0)
        self.declare_parameter("robot.camera_offset_from_center_cm", 9.5)
        self.declare_parameter("slam.motion_prediction_source", "cmd_vel")
        self.declare_parameter("slam.use_cmd_vel_fallback", True)
        self.declare_parameter("slam.use_known_start_pose", True)
        self.declare_parameter("slam.override_start_pose", False)
        self.declare_parameter("slam.surveyed_landmark_sigma_m", 0.05)
        self.declare_parameter("slam.mahalanobis_gate_chi2", 13.82)
        self.declare_parameter("slam.vo_sigma_x_m", 0.03)
        self.declare_parameter("slam.vo_sigma_y_m", 0.03)
        self.declare_parameter("slam.vo_sigma_theta_rad", 0.04)
        self.declare_parameter("slam.cmd_sigma_forward_mps", 0.15)
        self.declare_parameter("slam.cmd_sigma_lateral_mps", 0.05)
        self.declare_parameter("slam.cmd_sigma_yaw_radps", 0.20)
        self.declare_parameter("slam.meas_sigma_range_m", 0.05)
        self.declare_parameter("slam.meas_sigma_bearing_rad", 0.05)
        self.declare_parameter("slam.meas_range_scale_dist_m", 2.0)
        self.declare_parameter("output.output_dir", "hw5_results")

        landmarks_file = str(self.get_parameter("landmarks_file").value)
        start_x_cm = float(self.get_parameter("workspace.start_x_cm").value)
        start_y_cm = float(self.get_parameter("workspace.start_y_cm").value)
        start_yaw_rad = math.radians(float(self.get_parameter("workspace.start_yaw_deg").value))

        self.engine = HW5SlamEngine(
            landmarks_config_path=landmarks_file,
            start_pose_cm=(start_x_cm, start_y_cm, start_yaw_rad),
            camera_offset_from_center_m=float(self.get_parameter("robot.camera_offset_from_center_cm").value) / 100.0,
            motion_prediction_source=str(self.get_parameter("slam.motion_prediction_source").value),
            use_cmd_vel_fallback=bool(self.get_parameter("slam.use_cmd_vel_fallback").value),
            use_known_start_pose=bool(self.get_parameter("slam.use_known_start_pose").value),
            surveyed_landmark_sigma_m=float(self.get_parameter("slam.surveyed_landmark_sigma_m").value),
            vo_process_noise=(
                float(self.get_parameter("slam.vo_sigma_x_m").value),
                float(self.get_parameter("slam.vo_sigma_y_m").value),
                float(self.get_parameter("slam.vo_sigma_theta_rad").value),
            ),
            cmd_process_noise=(
                float(self.get_parameter("slam.cmd_sigma_forward_mps").value),
                float(self.get_parameter("slam.cmd_sigma_lateral_mps").value),
                float(self.get_parameter("slam.cmd_sigma_yaw_radps").value),
            ),
            base_measurement_noise=(
                float(self.get_parameter("slam.meas_sigma_range_m").value),
                float(self.get_parameter("slam.meas_sigma_bearing_rad").value),
            ),
            range_scale_dist_m=float(self.get_parameter("slam.meas_range_scale_dist_m").value),
            mahalanobis_gate=float(self.get_parameter("slam.mahalanobis_gate_chi2").value),
            override_start_pose=bool(self.get_parameter("slam.override_start_pose").value),
        )

        self.output_dir = Path(str(self.get_parameter("output.output_dir").value))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.detections_csv = self.output_dir / "hw5_detections.csv"
        self.detections_csv.write_text(
            "timestamp_s,family,tag_id,range_m,bearing_deg,x_rel_m,y_rel_m,decision_margin,accepted\n",
            encoding="utf-8",
        )

        self.lock = threading.Lock()
        self.last_cmd_time = time.monotonic()
        self.last_cmd_v = 0.0
        self.last_cmd_omega = 0.0
        self.last_motion_mono = 0.0
        self.motion_start_mono = 0.0

        self.tf_buffer = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)

        # Authoritative pose publications
        self.robot_pose_pub = self.create_publisher(PoseStamped, "/robot_pose", 10)
        self.slam_pose_pub = self.create_publisher(PoseWithCovarianceStamped, "/hw5/slam_pose", 10)
        self.slam_status_pub = self.create_publisher(String, "/hw5/slam_status", 10)
        self.landmarks_pub = self.create_publisher(MarkerArray, "/hw5/landmarks", 10)
        self.trajectory_pub = self.create_publisher(NavPath, "/hw5/trajectory", 10)

        self.det_sub = self.create_subscription(AprilTagDetectionArray, "/detections", self.on_detections, 10)
        self.cmd_sub = self.create_subscription(Twist, "/cmd_vel", self.on_cmd_vel, 10)

        self.status_timer = self.create_timer(0.1, self.publish_periodic_state)
        self.export_timer = self.create_timer(5.0, self.export_landmarks_csv)

        self.get_logger().info(f"HW5 SLAM initialized from {landmarks_file} (surveyed={self.engine.surveyed})")
        if not self.engine.surveyed:
            self.get_logger().warn(
                "hw5_landmarks.json has surveyed=false (placeholder coordinates). "
                "Running EKF-SLAM in landmark-discovery mode anchored at configured center start pose."
            )

    @staticmethod
    def _resolve_default_landmarks() -> str:
        candidates = []
        try:
            from ament_index_python.packages import get_package_share_directory
            candidates.append(Path(get_package_share_directory("robot_testing")) / "config/hw5_landmarks.json")
        except Exception:
            pass
        candidates.extend([
            Path(__file__).resolve().parent.parent / "config/hw5_landmarks.json",
            Path("config/hw5_landmarks.json"),
        ])
        for p in candidates:
            if p.exists():
                return str(p)
        return str(candidates[0])

    def _lookup_tag_tf(self, norm_family: str, tag_id: int, cam_frame: str, stamp_ns: int) -> Optional[np.ndarray]:
        """Lookup camera->tag TF strictly prioritizing the matching 36h11 AprilTag family."""
        if norm_family == "36h11":
            frame_candidates = [
                f"36h11:{tag_id}",
                f"tag36h11:{tag_id}",
                f"tag_{tag_id}",
                f"tag_36h11_{tag_id}",
            ]
        else:
            frame_candidates = [
                f"{norm_family}:{tag_id}",
                f"tag{norm_family}:{tag_id}",
            ]

        surveyed_lm = self.engine.surveyed_landmarks.get((norm_family, tag_id))
        if surveyed_lm is not None and surveyed_lm.frame not in frame_candidates:
            frame_candidates.append(surveyed_lm.frame)

        cam_candidates = [cam_frame, cam_frame.lstrip("/"), self.engine.camera_frame, "camera_frame"]
        cam_candidates = list(dict.fromkeys(c for c in cam_candidates if c))

        exact_stamp = Time(nanoseconds=stamp_ns, clock_type=self.get_clock().clock_type)
        for st in (exact_stamp, Time()):
            for cam in cam_candidates:
                for frame in frame_candidates:
                    try:
                        tf = self.tf_buffer.lookup_transform(cam, frame, st)
                        tf_stamp_ns = int(tf.header.stamp.sec) * 10**9 + int(tf.header.stamp.nanosec)
                        if stamp_ns > 0 and tf_stamp_ns > 0 and abs(stamp_ns - tf_stamp_ns) > 350_000_000:
                            continue
                        t = tf.transform.translation
                        q = tf.transform.rotation
                        return quaternion_transform((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))
                    except TransformException:
                        continue
        return None

    def on_cmd_vel(self, msg: Twist):
        now = time.monotonic()
        with self.lock:
            dt = max(0.0, min(now - self.last_cmd_time, 0.15))
            self.last_cmd_time = now
            # Predict using the previously active velocity over the elapsed dt
            if abs(self.last_cmd_v) > 1e-5 or abs(self.last_cmd_omega) > 1e-5:
                self.engine.predict_cmd_vel(self.last_cmd_v, self.last_cmd_omega, dt)
            new_v = float(msg.linear.x)
            new_w = float(msg.angular.z)
            was_moving = abs(self.last_cmd_v) > 1e-4 or abs(self.last_cmd_omega) > 1e-4
            is_moving = abs(new_v) > 1e-4 or abs(new_w) > 1e-4
            if is_moving:
                if not was_moving:
                    self.motion_start_mono = now
                self.last_motion_mono = now
            elif was_moving:
                self.last_motion_mono = now
            self.last_cmd_v = new_v
            self.last_cmd_omega = new_w

    def on_detections(self, msg: AprilTagDetectionArray):
        stamp = msg.header.stamp
        stamp_ns = int(stamp.sec) * 10**9 + int(stamp.nanosec)
        stamp_s = float(stamp.sec) + float(stamp.nanosec) * 1e-9

        now_mono = time.monotonic()
        with self.lock:
            moving = abs(self.last_cmd_v) > 1e-4 or abs(self.last_cmd_omega) > 1e-4
            draining = (now_mono - self.last_motion_mono) < 0.40
            if (moving or draining) and (now_mono - self.motion_start_mono) < 2.5:
                return

        cam_frame = msg.header.frame_id or self.engine.camera_frame

        det_inputs: List[DetectionInput] = []
        for det in msg.detections:
            norm_fam = normalize_family(det.family)
            t_cam_tag = self._lookup_tag_tf(norm_fam, int(det.id), cam_frame, stamp_ns)
            if t_cam_tag is None:
                continue
            det_inputs.append(DetectionInput(
                family=norm_fam,
                tag_id=int(det.id),
                hamming=int(det.hamming),
                decision_margin=float(det.decision_margin),
                t_cam_tag=t_cam_tag,
            ))

        if not det_inputs:
            return

        with self.lock:
            res = self.engine.process_detections(det_inputs, stamp_s=stamp_s, monotonic_now_s=time.monotonic())
            landmarks_snap = self.engine.get_landmarks_snapshot()

        if res.detections_summary:
            try:
                with open(self.detections_csv, "a", encoding="utf-8") as f:
                    for d in res.detections_summary:
                        f.write(
                            f"{d['timestamp_s']:.3f},{d['family']},{d['tag_id']},"
                            f"{d['range_m']:.4f},{d['bearing_deg']:.2f},"
                            f"{d['x_rel_m']:.4f},{d['y_rel_m']:.4f},"
                            f"{d['decision_margin']:.2f},{int(d['accepted'])}\n"
                        )
            except Exception:
                pass

        if res.visual_updated:
            self._publish_robot_pose(res.pose, stamp)
            self.get_logger().info(
                f"SLAM Visual Update: ({res.pose.x * 100:.1f}, {res.pose.y * 100:.1f}) cm, "
                f"yaw={math.degrees(res.pose.theta):.1f} deg | tags={[format_tag_key(k) for k in res.accepted_keys]}",
                throttle_duration_sec=1.5,
            )
        elif res.rejected_reasons:
            self.get_logger().warn(
                f"Detections rejected: {'; '.join(res.rejected_reasons)}",
                throttle_duration_sec=2.0,
            )

        self._publish_slam_pose_and_tf(res.pose, stamp)
        self._publish_landmarks(landmarks_snap, stamp)

    def _publish_robot_pose(self, pose: RobotPoseEstimate, stamp):
        msg = PoseStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = stamp
        msg.pose.position.x = float(pose.x)
        msg.pose.position.y = float(pose.y)
        msg.pose.position.z = 0.0
        msg.pose.orientation.z = math.sin(pose.theta / 2.0)
        msg.pose.orientation.w = math.cos(pose.theta / 2.0)
        self.robot_pose_pub.publish(msg)

    def _publish_slam_pose_and_tf(self, pose: RobotPoseEstimate, stamp=None):
        if stamp is None:
            stamp = self.get_clock().now().to_msg()
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = "map"
        msg.pose.pose.position.x = float(pose.x)
        msg.pose.pose.position.y = float(pose.y)
        msg.pose.pose.position.z = 0.0
        msg.pose.pose.orientation.z = math.sin(pose.theta / 2.0)
        msg.pose.pose.orientation.w = math.cos(pose.theta / 2.0)
        msg.pose.covariance[0] = float(pose.covariance[0, 0])
        msg.pose.covariance[7] = float(pose.covariance[1, 1])
        msg.pose.covariance[35] = float(pose.covariance[2, 2])
        self.slam_pose_pub.publish(msg)

        tf_msg = TransformStamped()
        tf_msg.header = msg.header
        tf_msg.child_frame_id = "base_link"
        tf_msg.transform.translation.x = float(pose.x)
        tf_msg.transform.translation.y = float(pose.y)
        tf_msg.transform.translation.z = 0.0
        tf_msg.transform.rotation = msg.pose.pose.orientation
        self.tf_broadcaster.sendTransform(tf_msg)

    def _publish_landmarks(self, landmarks_snap: Dict[str, dict], stamp=None):
        if stamp is None:
            stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        for idx, (tag_str, lm) in enumerate(sorted(landmarks_snap.items())):
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = stamp
            m.ns = "hw5_slam_landmarks"
            m.id = idx
            m.type = Marker.CYLINDER
            m.action = Marker.ADD
            m.pose.position.x = lm["x_m"]
            m.pose.position.y = lm["y_m"]
            m.pose.position.z = 0.1
            m.scale.x = m.scale.y = 0.14
            m.scale.z = 0.20
            m.color.a = 0.9
            m.color.r, m.color.g, m.color.b = 0.1, 0.75, 0.2
            arr.markers.append(m)
        self.landmarks_pub.publish(arr)

    def publish_periodic_state(self):
        with self.lock:
            pose = self.engine.robot_pose
            sigma_pos, sigma_theta = self.engine.pose_uncertainty()
            visual_age = (
                time.monotonic() - self.engine.last_visual_update_monotonic
                if self.engine.last_visual_update_monotonic > 0.0
                else -1.0
            )
            status = {
                "pose_initialized": self.engine.pose_initialized,
                "surveyed": self.engine.surveyed,
                "x_m": pose.x,
                "y_m": pose.y,
                "theta_rad": pose.theta,
                "sigma_pos_m": sigma_pos,
                "sigma_theta_rad": sigma_theta,
                "visual_age_s": visual_age,
                "observed_landmarks": self.engine.observed_landmarks_count,
                "total_landmarks_in_state": len(self.engine.ekf.landmarks),
                "total_visual_updates": self.engine.total_visual_updates,
                "landmarks": self.engine.get_landmarks_snapshot(),
            }
            traj = list(self.engine.trajectory_history[-500:])

        stamp = self.get_clock().now().to_msg()
        if self.engine.pose_initialized:
            self._publish_slam_pose_and_tf(pose, stamp)

        st_msg = String()
        st_msg.data = json.dumps(status)
        self.slam_status_pub.publish(st_msg)

        if traj:
            nav_path = NavPath()
            nav_path.header.frame_id = "map"
            nav_path.header.stamp = stamp
            for pt in traj:
                ps = PoseStamped()
                ps.header = nav_path.header
                ps.pose.position.x = pt["x_m"]
                ps.pose.position.y = pt["y_m"]
                ps.pose.orientation.z = math.sin(pt["theta_rad"] / 2.0)
                ps.pose.orientation.w = math.cos(pt["theta_rad"] / 2.0)
                nav_path.poses.append(ps)
            self.trajectory_pub.publish(nav_path)

    def export_landmarks_csv(self):
        with self.lock:
            snap = self.engine.get_landmarks_snapshot()
        out_path = self.output_dir / "hw5_landmarks_slam.csv"
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("family,tag_id,x_cm,y_cm,sigma_x_cm,sigma_y_cm,cov_xy,observations\n")
                for _, lm in sorted(snap.items()):
                    f.write(
                        f"{lm['family']},{lm['tag_id']},{lm['x_m']*100:.2f},{lm['y_m']*100:.2f},"
                        f"{lm['sigma_x_m']*100:.2f},{lm['sigma_y_m']*100:.2f},{lm['cov_xy']:.6f},"
                        f"{lm['observations']}\n"
                    )
        except Exception as e:
            self.get_logger().warn(f"Failed to export landmarks CSV: {e}")

    def destroy_node(self):
        self.export_landmarks_csv()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = HW5SlamNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
