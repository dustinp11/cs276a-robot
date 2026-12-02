"""Reused HW3 EKF-SLAM, Visual Odometry, and Camera Coordinate Transforms.

Directly adapted from hw3/hw3/slam_vision.py (main branch) for HW5 integration:
- Coordinates & geometry transformations (wrap_angle, transforms, CameraExtrinsics)
- VisualMotionEstimator (inter-frame AprilTag relative motion)
- EkfSlam (2D EKF-SLAM with range/bearing updates, Joseph-form covariance,
  Mahalanobis outlier gating, and dynamic landmark discovery)

Extended minimally for HW5:
- Supports tuple keys (family, tag_id) so 36h11 and 41h12 tags with overlapping
  numeric IDs never collide.
- Supports preloading surveyed landmarks and initializing/re-anchoring robot pose
  from HW4 PnP visual localization when surveyed=true.
- Has zero hard ROS/serial import dependencies so it runs identically in ROS 2
  and offline Python validation.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np


def wrap_angle(angle: float) -> float:
    """Normalize angle to [-pi, pi)."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def euler_to_rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Create a 3x3 rotation matrix from Z-Y-X Euler angles (radians)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=float)


def quaternion_to_rotation_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Convert quaternion (x, y, z, w) to 3x3 rotation matrix."""
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-9:
        return np.eye(3, dtype=float)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def make_transform(rotation_matrix: np.ndarray, translation: Union[np.ndarray, list, tuple]) -> np.ndarray:
    """Create a 4x4 homogeneous transformation matrix."""
    t = np.eye(4, dtype=float)
    t[:3, :3] = np.asarray(rotation_matrix, dtype=float)
    t[:3, 3] = np.asarray(translation, dtype=float).flatten()[:3]
    return t


def invert_transform(t: np.ndarray) -> np.ndarray:
    """Invert a 4x4 rigid transformation matrix."""
    inv = np.eye(4, dtype=float)
    r = t[:3, :3]
    p = t[:3, 3]
    inv[:3, :3] = r.T
    inv[:3, 3] = -r.T @ p
    return inv


class CameraExtrinsics:
    """Converts camera optical coordinates (+Z fwd, +X right, +Y down) into robot base coordinates."""

    def __init__(
        self,
        x_m: float = 0.0,
        y_m: float = 0.0,
        z_m: float = 0.2,
        roll_deg: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
    ):
        self.xyz = np.array([x_m, y_m, z_m], dtype=float)
        self.rpy_rad = np.radians([roll_deg, pitch_deg, yaw_deg])
        self.optical_to_body = np.array([
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ], dtype=float)
        r_mount = euler_to_rotation_matrix(*self.rpy_rad)
        self.r_base_cam = r_mount @ self.optical_to_body
        self.t_base_cam = make_transform(self.r_base_cam, self.xyz)
        self.t_cam_base = invert_transform(self.t_base_cam)

    def camera_to_base_transform(self, t_cam_landmark: np.ndarray) -> np.ndarray:
        return self.t_base_cam @ t_cam_landmark

    def landmark_in_base_2d(self, t_cam_landmark: np.ndarray) -> Tuple[float, float, float]:
        t_base_l = self.camera_to_base_transform(t_cam_landmark)
        x_rel = float(t_base_l[0, 3])
        y_rel = float(t_base_l[1, 3])
        yaw_rel = float(math.atan2(t_base_l[1, 0], t_base_l[0, 0]))
        return x_rel, y_rel, yaw_rel

    def landmark_range_bearing(self, t_cam_landmark: np.ndarray) -> Tuple[float, float]:
        x_rel, y_rel, _ = self.landmark_in_base_2d(t_cam_landmark)
        return float(math.hypot(x_rel, y_rel)), float(math.atan2(y_rel, x_rel))


@dataclass(frozen=True)
class TagObservation:
    tag_key: Any
    family: str
    tag_id: int
    t_cam_tag: np.ndarray
    t_base_tag: np.ndarray
    decision_margin: float
    hamming: int
    distance_m: float
    quality_weight: float


@dataclass(frozen=True)
class FrameObservation:
    stamp_ns: int
    stamp_s: float
    tags: Dict[Any, TagObservation]


@dataclass(frozen=True)
class VisualMotionEstimate:
    dx: float
    dy: float
    dtheta: float
    covariance: np.ndarray
    t1_s: float
    t2_s: float
    dt_s: float
    matched_tag_keys: Tuple[Any, ...]
    valid: bool
    status_message: str


class VisualMotionEstimator:
    """Estimates relative robot motion between consecutive camera frames using AprilTags."""

    def __init__(
        self,
        extrinsics: Optional[CameraExtrinsics] = None,
        min_common_tags: int = 1,
        max_dt_s: float = 1.5,
        max_trans_disagreement_m: float = 0.35,
        max_rot_disagreement_deg: float = 25.0,
        base_trans_noise_m: float = 0.02,
        base_rot_noise_rad: float = 0.03,
    ):
        self.extrinsics = extrinsics if extrinsics is not None else CameraExtrinsics()
        self.min_common_tags = min_common_tags
        self.max_dt_s = max_dt_s
        self.max_trans_disagreement_m = max_trans_disagreement_m
        self.max_rot_disagreement_rad = math.radians(max_rot_disagreement_deg)
        self.base_trans_noise_m = base_trans_noise_m
        self.base_rot_noise_rad = base_rot_noise_rad
        self.previous_frame: Optional[FrameObservation] = None

    def estimate_motion(
        self,
        t_base_tags_current: Dict[Any, np.ndarray],
        stamp_s: float,
        stamp_ns: int = 0,
        margins: Optional[Dict[Any, float]] = None,
    ) -> VisualMotionEstimate:
        curr_tags = {}
        for tag_key, t_base in t_base_tags_current.items():
            dist = float(np.linalg.norm(t_base[:3, 3]))
            margin = margins.get(tag_key, 30.0) if margins else 30.0
            quality = float(np.clip(margin / 50.0, 0.2, 2.0))
            if isinstance(tag_key, tuple) and len(tag_key) == 2:
                fam, tid = str(tag_key[0]), int(tag_key[1])
            else:
                fam, tid = '36h11', int(tag_key)
            curr_tags[tag_key] = TagObservation(
                tag_key=tag_key, family=fam, tag_id=tid, t_cam_tag=np.eye(4),
                t_base_tag=t_base, decision_margin=margin, hamming=0,
                distance_m=dist, quality_weight=quality,
            )
        current_frame = FrameObservation(stamp_ns=stamp_ns, stamp_s=stamp_s, tags=curr_tags)
        if self.previous_frame is None:
            self.previous_frame = current_frame
            return VisualMotionEstimate(
                dx=0.0, dy=0.0, dtheta=0.0, covariance=np.eye(3) * 1e6,
                t1_s=stamp_s, t2_s=stamp_s, dt_s=0.0, matched_tag_keys=(),
                valid=False, status_message='Initial frame',
            )

        prev_stamp = self.previous_frame.stamp_s
        common_keys = sorted(set(self.previous_frame.tags.keys()) & set(curr_tags.keys()), key=str)
        dt = stamp_s - prev_stamp
        if dt <= 0.0 or dt > self.max_dt_s or len(common_keys) < self.min_common_tags:
            self.previous_frame = current_frame
            return VisualMotionEstimate(
                dx=0.0, dy=0.0, dtheta=0.0, covariance=np.eye(3) * 1e6,
                t1_s=prev_stamp, t2_s=stamp_s, dt_s=dt,
                matched_tag_keys=tuple(common_keys), valid=False,
                status_message=f'Insufficient common tags ({len(common_keys)}) or dt {dt:.2f}s',
            )

        dx_list, dy_list, dtheta_list, weights = [], [], [], []
        for tag_key in common_keys:
            t1 = self.previous_frame.tags[tag_key].t_base_tag
            t2 = curr_tags[tag_key].t_base_tag
            t_rel = t1 @ invert_transform(t2)
            dx_i = float(t_rel[0, 3])
            dy_i = float(t_rel[1, 3])
            dtheta_i = float(wrap_angle(math.atan2(t_rel[1, 0], t_rel[0, 0])))
            w_i = (self.previous_frame.tags[tag_key].quality_weight + curr_tags[tag_key].quality_weight) / 2.0
            dx_list.append(dx_i)
            dy_list.append(dy_i)
            dtheta_list.append(dtheta_i)
            weights.append(w_i)

        weights_arr = np.array(weights, dtype=float)
        weights_arr /= np.sum(weights_arr)
        dx_est = float(np.sum(np.array(dx_list) * weights_arr))
        dy_est = float(np.sum(np.array(dy_list) * weights_arr))
        sin_sum = float(np.sum(np.sin(dtheta_list) * weights_arr))
        cos_sum = float(np.sum(np.cos(dtheta_list) * weights_arr))
        dtheta_est = float(wrap_angle(math.atan2(sin_sum, cos_sum)))

        valid = True
        for dx_i, dy_i, dtheta_i in zip(dx_list, dy_list, dtheta_list):
            trans_err = math.hypot(dx_i - dx_est, dy_i - dy_est)
            rot_err = abs(wrap_angle(dtheta_i - dtheta_est))
            if trans_err > self.max_trans_disagreement_m or rot_err > self.max_rot_disagreement_rad:
                valid = False
                break

        var_trans = (self.base_trans_noise_m / math.sqrt(len(common_keys))) ** 2
        var_rot = (self.base_rot_noise_rad / math.sqrt(len(common_keys))) ** 2
        cov = np.diag([var_trans, var_trans, var_rot])
        self.previous_frame = current_frame
        return VisualMotionEstimate(
            dx=dx_est, dy=dy_est, dtheta=dtheta_est, covariance=cov,
            t1_s=prev_stamp, t2_s=stamp_s, dt_s=dt,
            matched_tag_keys=tuple(common_keys), valid=valid,
            status_message='OK' if valid else 'Rejected disagreement outlier',
        )


@dataclass(frozen=True)
class RobotPoseEstimate:
    x: float
    y: float
    theta: float
    covariance: np.ndarray


@dataclass(frozen=True)
class LandmarkEstimate:
    tag_key: Any
    x: float
    y: float
    covariance: np.ndarray
    observations: int = 0


class EkfSlam:
    """2D Extended Kalman Filter SLAM with dynamically discovered or surveyed AprilTag landmarks."""

    def __init__(
        self,
        initial_robot_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        initial_robot_sigma: Tuple[float, float, float] = (1e-3, 1e-3, 1e-3),
        vo_process_noise: Tuple[float, float, float] = (0.03, 0.03, 0.04),
        cmd_process_noise: Tuple[float, float, float] = (0.15, 0.05, 0.20),
        base_measurement_noise: Tuple[float, float] = (0.05, 0.05),
        range_scale_dist_m: float = 2.0,
        mahalanobis_gate: float = 35.0,
    ):
        self.mu = np.array(initial_robot_pose, dtype=float)
        self.P = np.diag(np.array(initial_robot_sigma, dtype=float) ** 2)
        self.landmarks: Dict[Any, int] = {}
        self.landmark_obs_counts: Dict[Any, int] = {}
        self.vo_process_noise = vo_process_noise
        self.cmd_process_noise = cmd_process_noise
        self.base_meas_noise = base_measurement_noise
        self.range_scale_dist_m = range_scale_dist_m
        self.mahalanobis_gate = mahalanobis_gate

    @property
    def robot_pose(self) -> RobotPoseEstimate:
        return RobotPoseEstimate(
            float(self.mu[0]),
            float(self.mu[1]),
            float(wrap_angle(self.mu[2])),
            self.P[:3, :3].copy(),
        )

    def get_landmark_pose(self, tag_key: Any) -> Optional[LandmarkEstimate]:
        if tag_key not in self.landmarks:
            return None
        idx = self.landmarks[tag_key]
        return LandmarkEstimate(
            tag_key=tag_key,
            x=float(self.mu[idx]),
            y=float(self.mu[idx + 1]),
            covariance=self.P[idx:idx + 2, idx:idx + 2].copy(),
            observations=self.landmark_obs_counts.get(tag_key, 0),
        )

    def set_robot_pose(
        self,
        x_m: float,
        y_m: float,
        theta_rad: float,
        sigma: Tuple[float, float, float] = (0.08, 0.08, 0.12),
    ):
        """Initialize or re-anchor robot pose while preserving existing landmarks in the state."""
        self.mu[0] = float(x_m)
        self.mu[1] = float(y_m)
        self.mu[2] = float(wrap_angle(theta_rad))
        self.P[:3, :] = 0.0
        self.P[:, :3] = 0.0
        self.P[:3, :3] = np.diag(np.array(sigma, dtype=float) ** 2)
        self._ensure_covariance_symmetry()

    def preload_landmark(self, tag_key: Any, x_m: float, y_m: float, sigma_m: float = 0.05):
        """Register a surveyed landmark prior in the EKF state vector."""
        if tag_key in self.landmarks:
            idx = self.landmarks[tag_key]
            self.mu[idx] = float(x_m)
            self.mu[idx + 1] = float(y_m)
            self.P[idx:idx + 2, idx:idx + 2] = np.diag([sigma_m ** 2, sigma_m ** 2])
            self._ensure_covariance_symmetry()
            return
        new_idx = len(self.mu)
        self.landmarks[tag_key] = new_idx
        self.landmark_obs_counts.setdefault(tag_key, 0)
        self.mu = np.append(self.mu, [float(x_m), float(y_m)])
        p_new = np.zeros((new_idx + 2, new_idx + 2), dtype=float)
        p_new[:new_idx, :new_idx] = self.P
        p_new[new_idx:, new_idx:] = np.diag([sigma_m ** 2, sigma_m ** 2])
        self.P = p_new
        self._ensure_covariance_symmetry()

    def predict_visual_odometry(self, dx: float, dy: float, dtheta: float, cov_override: Optional[np.ndarray] = None):
        c, s = math.cos(self.mu[2]), math.sin(self.mu[2])
        self.mu[0] += c * dx - s * dy
        self.mu[1] += s * dx + c * dy
        self.mu[2] = wrap_angle(self.mu[2] + dtheta)

        fx = np.eye(len(self.mu), dtype=float)
        fx[0, 2] = -s * dx - c * dy
        fx[1, 2] = c * dx - s * dy

        q = cov_override if cov_override is not None else np.diag(np.array(self.vo_process_noise) ** 2)
        q_full = np.zeros_like(self.P)
        q_full[:3, :3] = q
        self.P = fx @ self.P @ fx.T + q_full
        self._ensure_covariance_symmetry()

    def predict_commanded_velocity(self, v_mps: float, omega_radps: float, dt_s: float):
        if dt_s <= 0.0:
            return
        theta = self.mu[2]
        if abs(omega_radps) < 1e-4:
            dx = v_mps * dt_s * math.cos(theta)
            dy = v_mps * dt_s * math.sin(theta)
            dtheta = 0.0
            fx = np.eye(len(self.mu), dtype=float)
            fx[0, 2] = -v_mps * dt_s * math.sin(theta)
            fx[1, 2] = v_mps * dt_s * math.cos(theta)
        else:
            r = v_mps / omega_radps
            dtheta = omega_radps * dt_s
            dx = -r * math.sin(theta) + r * math.sin(theta + dtheta)
            dy = r * math.cos(theta) - r * math.cos(theta + dtheta)
            fx = np.eye(len(self.mu), dtype=float)
            fx[0, 2] = -r * math.cos(theta) + r * math.cos(theta + dtheta)
            fx[1, 2] = -r * math.sin(theta) + r * math.sin(theta + dtheta)

        self.mu[0] += dx
        self.mu[1] += dy
        self.mu[2] = wrap_angle(self.mu[2] + dtheta)

        v_scale = max(0.15, abs(v_mps) / 0.28) if abs(v_mps) > 1e-4 else 0.15
        w_scale = max(0.15, abs(omega_radps) / 1.31) if abs(omega_radps) > 1e-4 else 0.15
        sigma_f, sigma_l, sigma_y = self.cmd_process_noise
        q = np.diag([
            (sigma_f * v_scale) ** 2 * dt_s,
            (sigma_l * v_scale) ** 2 * dt_s,
            (sigma_y * w_scale) ** 2 * dt_s,
        ])
        q_full = np.zeros_like(self.P)
        q_full[:3, :3] = q
        self.P = fx @ self.P @ fx.T + q_full
        self._ensure_covariance_symmetry()

    def update_landmark(self, tag_key: Any, x_rel: float, y_rel: float, noise_override: Optional[np.ndarray] = None) -> bool:
        r_meas = math.hypot(x_rel, y_rel)
        beta_meas = wrap_angle(math.atan2(y_rel, x_rel))
        scale = max(1.0, r_meas / self.range_scale_dist_m)
        r_mat = (
            noise_override
            if noise_override is not None
            else np.diag([(self.base_meas_noise[0] * scale) ** 2, (self.base_meas_noise[1] * scale) ** 2])
        )

        if tag_key not in self.landmarks:
            self._initialize_landmark(tag_key, r_meas, beta_meas, r_mat)
            self.landmark_obs_counts[tag_key] = self.landmark_obs_counts.get(tag_key, 0) + 1
            return True

        idx = self.landmarks[tag_key]
        rx, ry, rtheta = self.mu[0], self.mu[1], self.mu[2]
        lx, ly = self.mu[idx], self.mu[idx + 1]
        dx, dy = lx - rx, ly - ry
        q = dx * dx + dy * dy
        sqrt_q = math.sqrt(max(1e-8, q))

        r_pred = sqrt_q
        beta_pred = wrap_angle(math.atan2(dy, dx) - rtheta)

        delta_z = np.array([r_meas - r_pred, wrap_angle(beta_meas - beta_pred)], dtype=float)
        h = np.zeros((2, len(self.mu)), dtype=float)
        h[0, 0] = -dx / sqrt_q
        h[0, 1] = -dy / sqrt_q
        h[0, 2] = 0.0
        h[0, idx] = dx / sqrt_q
        h[0, idx + 1] = dy / sqrt_q
        h[1, 0] = dy / q
        h[1, 1] = -dx / q
        h[1, 2] = -1.0
        h[1, idx] = -dy / q
        h[1, idx + 1] = dx / q

        s_mat = h @ self.P @ h.T + r_mat
        inv_s = np.linalg.inv(s_mat)
        mahalanobis = float(delta_z.T @ inv_s @ delta_z)
        if mahalanobis > self.mahalanobis_gate:
            return False

        k_gain = self.P @ h.T @ inv_s
        self.mu += k_gain @ delta_z
        self.mu[2] = wrap_angle(self.mu[2])
        eye = np.eye(len(self.mu))
        self.P = (eye - k_gain @ h) @ self.P @ (eye - k_gain @ h).T + k_gain @ r_mat @ k_gain.T
        self._ensure_covariance_symmetry()
        self.landmark_obs_counts[tag_key] = self.landmark_obs_counts.get(tag_key, 0) + 1
        return True

    def _initialize_landmark(self, tag_key: Any, r_meas: float, beta_meas: float, r_mat: np.ndarray):
        rx, ry, rtheta = self.mu[0], self.mu[1], self.mu[2]
        angle = rtheta + beta_meas
        lx = rx + r_meas * math.cos(angle)
        ly = ry + r_meas * math.sin(angle)

        new_idx = len(self.mu)
        self.landmarks[tag_key] = new_idx
        self.mu = np.append(self.mu, [lx, ly])

        g_p = np.array([
            [1.0, 0.0, -r_meas * math.sin(angle)],
            [0.0, 1.0, r_meas * math.cos(angle)],
        ], dtype=float)
        g_z = np.array([
            [math.cos(angle), -r_meas * math.sin(angle)],
            [math.sin(angle), r_meas * math.cos(angle)],
        ], dtype=float)

        p_new = np.zeros((new_idx + 2, new_idx + 2), dtype=float)
        p_new[:new_idx, :new_idx] = self.P
        p_robot = self.P[:3, :3]
        p_lm = g_p @ p_robot @ g_p.T + g_z @ r_mat @ g_z.T
        p_new[new_idx:, new_idx:] = p_lm
        p_cross = g_p @ self.P[:3, :]
        p_new[new_idx:, :new_idx] = p_cross
        p_new[:new_idx, new_idx:] = p_cross.T
        self.P = p_new
        self._ensure_covariance_symmetry()

    def _ensure_covariance_symmetry(self):
        self.P = 0.5 * (self.P + self.P.T)
        diag = np.diag(self.P)
        if np.any(diag < 0.0):
            self.P += np.eye(len(self.mu)) * 1e-6
