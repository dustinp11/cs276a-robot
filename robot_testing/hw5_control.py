"""HW5 Behavior Coordinator and Closed-Loop Square-Spiral Navigation Controller.

Integrates:
- HW4 Safe Motion & Recovery Mechanics (execute_turn with damping scale,
  bounded execute_drive with settle_time_s, 30-deg incremental search recovery,
  calibrated speed_mps=0.28 and turn_rate=1.309 rad/s)
- HW3 EKF-SLAM authoritative pose and covariance feedback (via HW5SlamNode)
- HW5 Square-Spiral Coverage Planner, 2D Coverage Grid, and Boundary Monitor
"""

from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from robot_testing.hw3_ekf_slam import wrap_angle
from robot_testing.hw5_coverage import (
    BoundaryMonitor,
    CoverageConfig,
    CoverageGuaranteeAnalyzer,
    CoverageTracker,
    SpiralWaypoint,
    SquareSpiralPlanner,
)


class HW5State(Enum):
    IDLE = "IDLE"
    INITIALIZE = "INITIALIZE"
    CONFIRM_CENTER = "CONFIRM_CENTER"
    INITIAL_ROTATION_360 = "INITIAL_ROTATION_360"
    PLAN_SPIRAL = "PLAN_SPIRAL"
    COVERAGE_ORIENT = "COVERAGE_ORIENT"
    COVERAGE_DRIVE = "COVERAGE_DRIVE"
    CLEANUP_ORIENT = "CLEANUP_ORIENT"
    CLEANUP_DRIVE = "CLEANUP_DRIVE"
    LOCALIZATION_RECOVERY = "LOCALIZATION_RECOVERY"
    COMPLETED = "COMPLETED"
    STOPPED = "STOPPED"


@dataclass
class MotionConfig:
    """HW4 safe-run calibrated motion and reliability thresholds."""
    speed_mps: float = 0.28
    max_forward_step_m: float = 0.40
    turn_time_360_s: float = 4.8
    turn_motor_power: float = 0.38
    settle_time_s: float = 1.2
    position_tolerance_m: float = 0.06
    heading_tolerance_rad: float = math.radians(7.0)
    search_step_deg: float = 30.0
    init_spin_step_deg: float = 30.0
    init_spin_target_deg: float = 350.0
    max_init_spin_deg: float = 720.0
    max_turn_pulse_deg: float = 45.0
    max_pose_age_s: float = 3.5
    max_pos_uncertainty_m: float = 0.35
    max_heading_uncertainty_rad: float = 0.35
    min_landmarks_for_init: int = 2
    min_visual_updates_for_init: int = 3
    confirm_center_move: bool = True
    center_tolerance_m: float = 0.20

    @property
    def turn_rate_radps(self) -> float:
        return 2.0 * math.pi / max(self.turn_time_360_s, 0.1)


@dataclass
class MotionDirective:
    """Discrete closed-loop action returned by HW5BehaviorCoordinator."""
    action: str  # "WAIT", "TURN", "DRIVE", "RECOVER", "STOP", "DONE"
    value: float = 0.0  # angle_rad for TURN, distance_m for DRIVE
    state: HW5State = HW5State.IDLE
    status: str = ""


class HW5BehaviorCoordinator:
    """Pure-Python state machine coordinating HW5 initialization, 360 spin, spiral coverage, and recovery."""

    def __init__(
        self,
        coverage_cfg: CoverageConfig,
        motion_cfg: MotionConfig,
        start_cm: Tuple[float, float] = (150.0, 150.0),
        start_yaw_rad: float = math.pi / 2.0,
    ):
        self.coverage_cfg = coverage_cfg
        self.motion_cfg = motion_cfg
        self.start_cm = start_cm

        self.planner = SquareSpiralPlanner(coverage_cfg)
        self.boundary_monitor: BoundaryMonitor = self.planner.boundary_monitor
        self.tracker = CoverageTracker(coverage_cfg)

        self.state = HW5State.IDLE
        self.waypoints: List[SpiralWaypoint] = []
        self.current_wp_idx = 0

        # Authoritative SLAM state snapshot
        self.pose_initialized = False
        self.surveyed = False
        self.current_x_m = start_cm[0] / 100.0
        self.current_y_m = start_cm[1] / 100.0
        self.current_yaw_rad = wrap_angle(start_yaw_rad)
        self.sigma_pos_m = 0.0
        self.sigma_theta_rad = 0.0
        self.observed_landmarks = 0
        self.total_visual_updates = 0
        self.last_visual_time_s = 0.0

        # 360-degree visual spin tracking
        self.spin_started = False
        self.spin_prev_yaw = 0.0
        self.spin_accum_rad = 0.0
        self.spin_commanded_rad = 0.0
        self.spin_steps = 0

        # Stats & events
        self.recovery_attempts = 0
        self.boundary_clamps = 0
        self._wp_block_streak = 0
        self._last_blocked_wp = -1
        self.cleanup_target_center_cm: Optional[Tuple[float, float]] = None
        self.cleanup_visited_targets: List[Tuple[float, float]] = []
        self.cleanup_targets_visited: int = 0
        self.spiral_end_coverage_pct: Optional[float] = None
        self.spiral_end_reachable_pct: Optional[float] = None
        self.state_before_recovery: Optional[HW5State] = None
        self._visual_updates_before_drive: Optional[int] = None
        self._init_wait_start_s: Optional[float] = None
        self.coverup_only = False
        self.events: List[dict] = []
        self.stop_reason = ""

    def seed_coverup_state(
        self,
        covered_grid,
        start_x_cm: float,
        start_y_cm: float,
        start_yaw_rad: float,
    ) -> None:
        """Preload prior coverage mask and pose to run missed-spot cleanup directly."""
        if covered_grid.shape != self.tracker.covered.shape:
            raise ValueError(
                f"Prior coverage grid shape {covered_grid.shape} does not match {self.tracker.covered.shape}"
            )
        self.tracker.covered[:] = covered_grid.astype(bool)
        self.start_cm = (float(start_x_cm), float(start_y_cm))
        self.current_x_m = float(start_x_cm) / 100.0
        self.current_y_m = float(start_y_cm) / 100.0
        self.current_yaw_rad = wrap_angle(float(start_yaw_rad))
        self.coverup_only = True
        self.tracker.mark_motion(self.current_x_m * 100.0, self.current_y_m * 100.0, self.current_yaw_rad, 0.0)
        self.spiral_end_coverage_pct = round(self.tracker.coverage_percentage, 2)
        self.spiral_end_reachable_pct = round(self.tracker.reachable_coverage_percentage, 2)

    def log_event(self, now_s: float, event_type: str, detail: str, extra: Optional[dict] = None):
        entry = {
            "timestamp_s": round(now_s, 3),
            "event": event_type,
            "state": self.state.value,
            "detail": detail,
            "x_cm": round(self.current_x_m * 100.0, 2),
            "y_cm": round(self.current_y_m * 100.0, 2),
            "yaw_deg": round(math.degrees(self.current_yaw_rad), 2),
            "coverage_pct": round(self.tracker.coverage_percentage, 2),
            "landmarks": self.observed_landmarks,
        }
        if extra:
            entry.update(extra)
        self.events.append(entry)

    def _set_state(self, new_state: HW5State, now_s: float, reason: str):
        if new_state != self.state:
            old = self.state.value
            self.state = new_state
            self.log_event(now_s, "STATE_TRANSITION", f"{old} -> {new_state.value}: {reason}")

    def update_visual_pose(self, x_m: float, y_m: float, yaw_rad: float, now_s: float):
        self.current_x_m = float(x_m)
        self.current_y_m = float(y_m)
        self.current_yaw_rad = wrap_angle(yaw_rad)
        self.last_visual_time_s = float(now_s)
        self.pose_initialized = True
        self.tracker.mark_motion(self.current_x_m * 100.0, self.current_y_m * 100.0, self.current_yaw_rad, now_s)

    def update_slam_state(
        self,
        x_m: float,
        y_m: float,
        yaw_rad: float,
        sigma_pos_m: float,
        sigma_theta_rad: float,
        pose_initialized: bool,
        surveyed: bool,
        observed_landmarks: int,
        total_visual_updates: int,
        now_s: float,
        update_visual_time: bool = True,
    ):
        self.current_x_m = float(x_m)
        self.current_y_m = float(y_m)
        self.current_yaw_rad = wrap_angle(yaw_rad)
        self.sigma_pos_m = float(sigma_pos_m)
        self.sigma_theta_rad = float(sigma_theta_rad)
        self.pose_initialized = bool(pose_initialized)
        self.surveyed = bool(surveyed)
        self.observed_landmarks = int(observed_landmarks)
        if total_visual_updates > self.total_visual_updates:
            self.total_visual_updates = int(total_visual_updates)
            if update_visual_time:
                self.last_visual_time_s = float(now_s)
        if self.pose_initialized:
            self.tracker.mark_motion(self.current_x_m * 100.0, self.current_y_m * 100.0, self.current_yaw_rad, now_s)

    def is_pose_fresh(self, now_s: float) -> bool:
        if self.last_visual_time_s <= 0.0:
            return False
        return (now_s - self.last_visual_time_s) <= self.motion_cfg.max_pose_age_s

    def is_pose_reliable(self, now_s: float) -> Tuple[bool, str]:
        if not self.pose_initialized:
            return False, "SLAM pose not initialized"
        if not self.is_pose_fresh(now_s):
            age = now_s - self.last_visual_time_s if self.last_visual_time_s > 0.0 else math.inf
            return False, f"Visual SLAM stale (age={age:.2f}s > {self.motion_cfg.max_pose_age_s:.2f}s)"
        if self.sigma_pos_m > self.motion_cfg.max_pos_uncertainty_m:
            return False, f"Position sigma too high ({self.sigma_pos_m:.3f}m > {self.motion_cfg.max_pos_uncertainty_m:.3f}m)"
        if self.sigma_theta_rad > self.motion_cfg.max_heading_uncertainty_rad:
            return False, f"Heading sigma too high ({math.degrees(self.sigma_theta_rad):.1f}deg)"
        return True, "OK"

    def current_target_xy_m(self) -> Tuple[float, float]:
        if self.state == HW5State.CONFIRM_CENTER:
            return self.start_cm[0] / 100.0, self.start_cm[1] / 100.0
        if (
            self.state in (HW5State.CLEANUP_ORIENT, HW5State.CLEANUP_DRIVE)
            and self.cleanup_target_center_cm is not None
        ):
            return self.cleanup_target_center_cm[0] / 100.0, self.cleanup_target_center_cm[1] / 100.0
        if 0 <= self.current_wp_idx < len(self.waypoints):
            wp = self.waypoints[self.current_wp_idx]
            return wp.x_m, wp.y_m
        return self.current_x_m, self.current_y_m

    def step(self, now_s: float) -> MotionDirective:
        if self.state in (HW5State.COMPLETED, HW5State.STOPPED):
            return MotionDirective("DONE", 0.0, self.state, self.stop_reason or "Finished")

        if self.state == HW5State.IDLE:
            self._init_wait_start_s = now_s
            self._set_state(HW5State.INITIALIZE, now_s, "Starting HW5 mission")
            return MotionDirective("WAIT", 0.0, self.state, "Initializing SLAM")

        if self.state == HW5State.INITIALIZE:
            if not self.pose_initialized or self.total_visual_updates == 0:
                if self._init_wait_start_s is None:
                    self._init_wait_start_s = now_s
                if now_s - self._init_wait_start_s > 2.5:
                    self.state_before_recovery = HW5State.INITIALIZE
                    self._set_state(
                        HW5State.LOCALIZATION_RECOVERY,
                        now_s,
                        "No initial AprilTag detected; rotating in place to search",
                    )
                    return MotionDirective("RECOVER", 0.0, self.state, "Rotating in place to acquire initial AprilTag")
                return MotionDirective("WAIT", 0.0, self.state, "Waiting for initial AprilTag SLAM observation")
            if self.coverup_only:
                self.spiral_end_coverage_pct = round(self.tracker.coverage_percentage, 2)
                self.spiral_end_reachable_pct = round(self.tracker.reachable_coverage_percentage, 2)
                self.log_event(
                    now_s,
                    "COVERUP_START",
                    f"Starting cover-up cleanup from ({self.current_x_m * 100:.1f}, {self.current_y_m * 100:.1f}) cm "
                    f"with {self.tracker.reachable_coverage_percentage:.1f}% reachable covered",
                )
                return self._begin_next_cleanup(now_s)
            sx_m, sy_m = self.start_cm[0] / 100.0, self.start_cm[1] / 100.0
            dist_to_center = math.hypot(sx_m - self.current_x_m, sy_m - self.current_y_m)
            if (
                self.surveyed
                and self.motion_cfg.confirm_center_move
                and dist_to_center > self.motion_cfg.center_tolerance_m
            ):
                self._set_state(
                    HW5State.CONFIRM_CENTER,
                    now_s,
                    f"Moving {dist_to_center * 100:.1f} cm to workspace center",
                )
            else:
                self._set_state(
                    HW5State.INITIAL_ROTATION_360,
                    now_s,
                    f"Center confirmed (offset={dist_to_center * 100:.1f} cm); starting 360-deg SLAM scan",
                )
                return self._step_initial_rotation(now_s)

        if self.state == HW5State.CONFIRM_CENTER:
            return self._step_confirm_center(now_s)

        if self.state == HW5State.INITIAL_ROTATION_360:
            return self._step_initial_rotation(now_s)

        if self.state == HW5State.PLAN_SPIRAL:
            return self._step_plan_spiral(now_s)

        if self.state == HW5State.LOCALIZATION_RECOVERY:
            if self.state_before_recovery == HW5State.INITIALIZE:
                if self.pose_initialized and self.total_visual_updates > 0:
                    self._set_state(HW5State.INITIALIZE, now_s, "Initial AprilTag acquired; resuming")
                    return MotionDirective("WAIT", 0.0, self.state, "Initial AprilTag acquired")
                return MotionDirective("RECOVER", 0.0, self.state, "Searching for initial AprilTag")
            ok, reason = self.is_pose_reliable(now_s)
            if ok:
                self._visual_updates_before_drive = None
                resume_state = self.state_before_recovery or HW5State.COVERAGE_ORIENT
                self._set_state(resume_state, now_s, "Localization recovered; resuming")
                return MotionDirective("WAIT", 0.0, self.state, "Localization recovered")
            return MotionDirective("RECOVER", 0.0, self.state, reason)

        if self.state in (HW5State.COVERAGE_ORIENT, HW5State.COVERAGE_DRIVE):
            return self._step_coverage(now_s)

        if self.state in (HW5State.CLEANUP_ORIENT, HW5State.CLEANUP_DRIVE):
            return self._step_cleanup(now_s)

        return MotionDirective("WAIT", 0.0, self.state, "Idle")

    def _step_confirm_center(self, now_s: float) -> MotionDirective:
        ok, reason = self.is_pose_reliable(now_s)
        if not ok:
            self.state_before_recovery = HW5State.CONFIRM_CENTER
            self._set_state(HW5State.LOCALIZATION_RECOVERY, now_s, reason)
            return MotionDirective("RECOVER", 0.0, self.state, reason)

        tx_m, ty_m = self.start_cm[0] / 100.0, self.start_cm[1] / 100.0
        dx, dy = tx_m - self.current_x_m, ty_m - self.current_y_m
        dist = math.hypot(dx, dy)
        if dist <= self.motion_cfg.center_tolerance_m:
            self._set_state(HW5State.INITIAL_ROTATION_360, now_s, "Center reached; starting 360-deg SLAM rotation")
            return self._step_initial_rotation(now_s)

        desired_yaw = math.atan2(dy, dx)
        heading_err = wrap_angle(desired_yaw - self.current_yaw_rad)
        if abs(heading_err) > self.motion_cfg.heading_tolerance_rad:
            turn_step = math.copysign(
                min(abs(heading_err), math.radians(self.motion_cfg.max_turn_pulse_deg)),
                heading_err,
            )
            return MotionDirective("TURN", turn_step, self.state, f"Aligning to center (err={math.degrees(heading_err):.1f} deg)")

        safe_cm = self.boundary_monitor.safe_forward_distance_cm(
            self.current_x_m * 100.0,
            self.current_y_m * 100.0,
            self.current_yaw_rad,
            min(dist, self.motion_cfg.max_forward_step_m) * 100.0,
        )
        if safe_cm < 3.0:
            self._set_state(HW5State.INITIAL_ROTATION_360, now_s, "Boundary prevents further centering; starting 360 spin")
            return self._step_initial_rotation(now_s)
        return MotionDirective("DRIVE", safe_cm / 100.0, self.state, f"Driving to center ({dist * 100:.1f} cm remaining)")

    def _step_initial_rotation(self, now_s: float) -> MotionDirective:
        if not self.spin_started:
            self.spin_started = True
            self.spin_prev_yaw = self.current_yaw_rad
            self.spin_accum_rad = 0.0
            self.spin_commanded_rad = 0.0
            self.spin_steps = 0
            self.log_event(now_s, "INIT_SPIN_START", "Beginning 360-deg visual SLAM initialization rotation")
        else:
            dyaw = wrap_angle(self.current_yaw_rad - self.spin_prev_yaw)
            self.spin_accum_rad += dyaw
            self.spin_prev_yaw = self.current_yaw_rad

        target_rad = math.radians(self.motion_cfg.init_spin_target_deg)
        max_rad = math.radians(self.motion_cfg.max_init_spin_deg)
        enough_spin = self.spin_accum_rad >= target_rad and self.spin_steps >= 4
        slam_ready = (
            self.observed_landmarks >= self.motion_cfg.min_landmarks_for_init
            and self.total_visual_updates >= self.motion_cfg.min_visual_updates_for_init
            and self.sigma_pos_m <= self.motion_cfg.max_pos_uncertainty_m
            and self.sigma_theta_rad <= self.motion_cfg.max_heading_uncertainty_rad
        )

        if enough_spin and slam_ready:
            self.log_event(
                now_s,
                "INIT_SPIN_COMPLETE",
                f"360-deg visual spin complete ({math.degrees(self.spin_accum_rad):.1f} deg, "
                f"{self.observed_landmarks} landmarks, sigma_pos={self.sigma_pos_m * 100:.1f} cm)",
            )
            self._set_state(HW5State.PLAN_SPIRAL, now_s, "SLAM initialized; planning inward square spiral")
            return self._step_plan_spiral(now_s)

        if self.spin_commanded_rad >= max_rad:
            if self.observed_landmarks >= 1 and self.is_pose_fresh(now_s):
                self.log_event(
                    now_s,
                    "INIT_SPIN_FALLBACK",
                    f"Max init spin reached with {self.observed_landmarks} landmark(s); proceeding cautiously",
                )
                self._set_state(HW5State.PLAN_SPIRAL, now_s, "Max init spin reached; planning spiral")
                return self._step_plan_spiral(now_s)
            self.stop_reason = (
                f"Initialization failed: only {self.observed_landmarks} landmarks observed after "
                f"{math.degrees(self.spin_commanded_rad):.0f} deg rotation"
            )
            self._set_state(HW5State.STOPPED, now_s, self.stop_reason)
            return MotionDirective("STOP", 0.0, self.state, self.stop_reason)

        if enough_spin and not slam_ready:
            self.log_event(
                now_s,
                "INIT_SPIN_EXTEND",
                f"360 deg spun but SLAM needs more observations (landmarks={self.observed_landmarks}, "
                f"sigma_pos={self.sigma_pos_m:.3f}m, sigma_theta={math.degrees(self.sigma_theta_rad):.1f}deg)",
            )

        step_rad = math.radians(self.motion_cfg.init_spin_step_deg)
        self.spin_commanded_rad += step_rad
        self.spin_steps += 1
        return MotionDirective(
            "TURN",
            step_rad,
            self.state,
            f"360-deg SLAM scan: visual={math.degrees(self.spin_accum_rad):.1f} deg, "
            f"landmarks={self.observed_landmarks}, sigma_pos={self.sigma_pos_m * 100:.1f} cm",
        )

    def _step_plan_spiral(self, now_s: float) -> MotionDirective:
        # Generate spiral centered at configured workspace center (150, 150) cm
        self.waypoints = self.planner.generate(start_camera_pose_cm=None)
        # Skip WP 0 (start anchor) if already close, just like HW4Navigator
        self.current_wp_idx = 1 if len(self.waypoints) > 1 else 0
        self.log_event(
            now_s,
            "SPIRAL_PLANNED",
            f"Generated {len(self.waypoints)} spiral waypoints (spacing={self.coverage_cfg.resolved_spacing_cm:.1f} cm)",
        )
        if not self.waypoints or self.current_wp_idx >= len(self.waypoints):
            self.stop_reason = "No spiral waypoints generated"
            self._set_state(HW5State.COMPLETED, now_s, self.stop_reason)
            return MotionDirective("DONE", 0.0, self.state, self.stop_reason)
        self._set_state(HW5State.COVERAGE_ORIENT, now_s, f"Navigating to spiral WP {self.current_wp_idx}")
        return self._step_coverage(now_s)

    def _robot_center_m(self) -> Tuple[float, float]:
        """Return robot geometric center (m) by backing out the forward camera offset."""
        cam_off_m = self.coverage_cfg.camera_offset_from_center_cm / 100.0
        return (
            self.current_x_m - cam_off_m * math.cos(self.current_yaw_rad),
            self.current_y_m - cam_off_m * math.sin(self.current_yaw_rad),
        )

    def _complete_mission(self, now_s: float, reason: str) -> MotionDirective:
        """Record completion reason and transition cleanly to COMPLETED."""
        self.stop_reason = reason
        self._set_state(HW5State.COMPLETED, now_s, self.stop_reason)
        return MotionDirective("DONE", 0.0, self.state, self.stop_reason)

    def _sweep_target_met(self) -> bool:
        """Return True when stop_on_coverage_threshold is enabled and reachable coverage hits threshold."""
        return (
            self.coverage_cfg.stop_on_coverage_threshold
            and self.tracker.reachable_coverage_percentage >= self.coverage_cfg.completion_threshold_pct
        )

    def _complete_sweep_target(self, now_s: float) -> MotionDirective:
        """Record spiral stats if not yet saved and complete mission at reachable-coverage threshold."""
        if self.spiral_end_coverage_pct is None:
            self.spiral_end_coverage_pct = round(self.tracker.coverage_percentage, 2)
        if self.spiral_end_reachable_pct is None:
            self.spiral_end_reachable_pct = round(self.tracker.reachable_coverage_percentage, 2)
        return self._complete_mission(
            now_s,
            f"Reachable coverage target reached: {self.tracker.reachable_coverage_percentage:.1f}% >= "
            f"{self.coverage_cfg.completion_threshold_pct:.1f}% "
            f"(sweep_zone={self.tracker.sweep_zone_coverage_percentage:.1f}%, "
            f"workspace={self.tracker.coverage_percentage:.1f}%)",
        )

    def _finish_spiral_or_start_cleanup(self, now_s: float, reason_prefix: str) -> MotionDirective:
        """Record end-of-spiral stats and either begin missed-spot cleanup or complete."""
        self.spiral_end_coverage_pct = round(self.tracker.coverage_percentage, 2)
        self.spiral_end_reachable_pct = round(self.tracker.reachable_coverage_percentage, 2)
        self.log_event(
            now_s,
            "SPIRAL_COMPLETE",
            f"{reason_prefix}: {self.tracker.sweep_zone_coverage_percentage:.1f}% sweep zone "
            f"({self.spiral_end_coverage_pct:.1f}% workspace, {self.spiral_end_reachable_pct:.1f}% reachable)",
        )
        if self._sweep_target_met():
            return self._complete_sweep_target(now_s)
        if (
            self.coverage_cfg.cleanup_enabled
            and self.tracker.reachable_coverage_percentage < self.coverage_cfg.cleanup_target_reachable_pct
        ):
            self._wp_block_streak = 0
            self._last_blocked_wp = -1
            return self._begin_next_cleanup(now_s)

        return self._complete_mission(
            now_s,
            f"{reason_prefix}! Covered {self.tracker.sweep_zone_coverage_percentage:.1f}% of sweep zone "
            f"({self.tracker.coverage_percentage:.1f}% workspace, {self.tracker.reachable_coverage_percentage:.1f}% reachable)",
        )

    def _begin_next_cleanup(self, now_s: float) -> MotionDirective:
        """Select the nearest uncovered safe center target, or finish if done."""
        if self._sweep_target_met():
            return self._complete_sweep_target(now_s)
        if self.tracker.reachable_coverage_percentage >= self.coverage_cfg.cleanup_target_reachable_pct:
            return self._complete_mission(
                now_s,
                f"Cleanup target reached! Covered {self.tracker.coverage_percentage:.1f}% of workspace "
                f"({self.tracker.reachable_coverage_percentage:.1f}% reachable)",
            )
        if self.cleanup_targets_visited >= self.coverage_cfg.max_cleanup_targets:
            return self._complete_mission(
                now_s,
                f"Spiral + cleanup complete (max {self.coverage_cfg.max_cleanup_targets} targets)! "
                f"Covered {self.tracker.coverage_percentage:.1f}% of workspace "
                f"({self.tracker.reachable_coverage_percentage:.1f}% reachable)",
            )

        rx_c, ry_c = self._robot_center_m()
        target = self.tracker.next_missed_spot_center(
            rx_c * 100.0,
            ry_c * 100.0,
            self.planner.safe_center_bounds_cm(),
            self.cleanup_visited_targets,
        )
        if target is None:
            return self._complete_mission(
                now_s,
                f"Spiral + cleanup complete! Covered {self.tracker.coverage_percentage:.1f}% of workspace "
                f"({self.tracker.reachable_coverage_percentage:.1f}% reachable)",
            )

        self.cleanup_target_center_cm = target
        self.cleanup_visited_targets.append(target)
        self.cleanup_targets_visited += 1
        self._wp_block_streak = 0
        self._last_blocked_wp = 10000 + self.cleanup_targets_visited
        self._set_state(
            HW5State.CLEANUP_ORIENT,
            now_s,
            f"Cleanup target {self.cleanup_targets_visited}: ({target[0]:.1f}, {target[1]:.1f}) cm",
        )
        return MotionDirective(
            "WAIT",
            0.0,
            self.state,
            f"Starting cleanup target {self.cleanup_targets_visited}",
        )

    def _orient_or_drive_toward(
        self,
        now_s: float,
        target_center_x_m: float,
        target_center_y_m: float,
        orient_state: HW5State,
        drive_state: HW5State,
        target_label: str,
        block_id: int,
    ) -> Tuple[Optional[MotionDirective], bool]:
        """Orient toward or drive safely toward a center target; returns (directive, should_skip)."""
        rx_c, ry_c = self._robot_center_m()
        dx = target_center_x_m - rx_c
        dy = target_center_y_m - ry_c
        dist = math.hypot(dx, dy)

        desired_yaw = math.atan2(dy, dx)
        heading_err = wrap_angle(desired_yaw - self.current_yaw_rad)
        if abs(heading_err) > self.motion_cfg.heading_tolerance_rad:
            self.state = orient_state
            turn_step = math.copysign(
                min(abs(heading_err), math.radians(self.motion_cfg.max_turn_pulse_deg)),
                heading_err,
            )
            return (
                MotionDirective(
                    "TURN",
                    turn_step,
                    self.state,
                    f"Orienting toward {target_label}: err={math.degrees(heading_err):.1f} deg",
                ),
                False,
            )

        desired_step_cm = min(dist, self.motion_cfg.max_forward_step_m) * 100.0
        wall_room_cm = self.boundary_monitor.safe_forward_distance_cm(
            self.current_x_m * 100.0,
            self.current_y_m * 100.0,
            self.current_yaw_rad,
            60.0,
            margin_cm=self.coverage_cfg.hard_wall_margin_cm,
        )
        if 20.0 < wall_room_cm < 58.0:
            desired_step_cm = min(desired_step_cm, max(20.0, wall_room_cm * 0.65))
        safe_step_cm = self.boundary_monitor.safe_forward_distance_cm(
            self.current_x_m * 100.0,
            self.current_y_m * 100.0,
            self.current_yaw_rad,
            desired_step_cm,
            margin_cm=self.coverage_cfg.hard_wall_margin_cm,
        )
        if safe_step_cm < desired_step_cm - 0.5:
            self.boundary_clamps += 1
            self.log_event(
                now_s,
                "BOUNDARY_CLAMP",
                f"Clamped step from {desired_step_cm:.1f} cm to {safe_step_cm:.1f} cm at {target_label}",
            )

        min_exec_step_cm = 6.0 if desired_step_cm >= 6.0 else 3.0
        if safe_step_cm < min_exec_step_cm:
            if self._last_blocked_wp == block_id:
                self._wp_block_streak += 1
            else:
                self._last_blocked_wp = block_id
                self._wp_block_streak = 1

            # Turn threshold MUST exceed execute_turn's 3.0 deg deadband to prevent a zero-sleep busy loop
            if self._wp_block_streak < 3 and abs(heading_err) >= math.radians(3.5):
                self.state = orient_state
                return (
                    MotionDirective(
                        "TURN",
                        heading_err,
                        self.state,
                        f"Boundary-guarded align toward {target_label} (err={math.degrees(heading_err):.1f} deg)",
                    ),
                    False,
                )
            self._wp_block_streak = 0
            return None, True

        if (
            self._visual_updates_before_drive is not None
            and self.total_visual_updates <= self._visual_updates_before_drive
        ):
            self.state_before_recovery = drive_state
            self._set_state(
                HW5State.LOCALIZATION_RECOVERY,
                now_s,
                "No AprilTag observed after last drive; rotating in place to reacquire",
            )
            return (
                MotionDirective(
                    "RECOVER",
                    0.0,
                    self.state,
                    "No AprilTag seen after last drive; rotating in place",
                ),
                False,
            )

        self._visual_updates_before_drive = self.total_visual_updates
        self.state = drive_state
        return (
            MotionDirective(
                "DRIVE",
                safe_step_cm / 100.0,
                self.state,
                f"Driving {safe_step_cm:.1f} cm toward {target_label} "
                f"(cov={self.tracker.coverage_percentage:.1f}%)",
            ),
            False,
        )

    def _step_cleanup(self, now_s: float) -> MotionDirective:
        """Visit missed uncovered reachable spots after the spiral completes."""
        if self._sweep_target_met():
            return self._complete_sweep_target(now_s)

        ok, reason = self.is_pose_reliable(now_s)
        if not ok:
            self.state_before_recovery = self.state
            self._set_state(HW5State.LOCALIZATION_RECOVERY, now_s, reason)
            return MotionDirective("RECOVER", 0.0, self.state, reason)

        if self.tracker.reachable_coverage_percentage >= self.coverage_cfg.cleanup_target_reachable_pct:
            return self._complete_mission(
                now_s,
                f"Cleanup target reached! Covered {self.tracker.coverage_percentage:.1f}% of workspace "
                f"({self.tracker.reachable_coverage_percentage:.1f}% reachable)",
            )

        if self.cleanup_target_center_cm is None:
            return self._begin_next_cleanup(now_s)

        tx_cm, ty_cm = self.cleanup_target_center_cm
        rx_c, ry_c = self._robot_center_m()
        dist = math.hypot(tx_cm / 100.0 - rx_c, ty_cm / 100.0 - ry_c)
        if dist <= 0.08:
            self.log_event(
                now_s,
                "CLEANUP_REACHED",
                f"Reached cleanup target {self.cleanup_targets_visited} ({tx_cm:.1f}, {ty_cm:.1f}) cm",
            )
            self.cleanup_target_center_cm = None
            return self._begin_next_cleanup(now_s)

        directive, should_skip = self._orient_or_drive_toward(
            now_s,
            tx_cm / 100.0,
            ty_cm / 100.0,
            HW5State.CLEANUP_ORIENT,
            HW5State.CLEANUP_DRIVE,
            f"cleanup #{self.cleanup_targets_visited}",
            10000 + self.cleanup_targets_visited,
        )
        if should_skip:
            self.log_event(
                now_s,
                "BOUNDARY_SKIP_CLEANUP",
                f"Virtual boundary reached near cleanup #{self.cleanup_targets_visited}; selecting next target",
            )
            self.cleanup_target_center_cm = None
            return self._begin_next_cleanup(now_s)

        assert directive is not None
        return directive

    def _step_coverage(self, now_s: float) -> MotionDirective:
        # 1. Immediate stop once reachable coverage reaches configured threshold (default 95%)
        if self._sweep_target_met():
            return self._complete_sweep_target(now_s)

        # 2. Localization reliability check (stop & recover if stale or uncertain)
        ok, reason = self.is_pose_reliable(now_s)
        if not ok:
            self.state_before_recovery = self.state
            self._set_state(HW5State.LOCALIZATION_RECOVERY, now_s, reason)
            return MotionDirective("RECOVER", 0.0, self.state, reason)

        # 3. Check remaining waypoints
        if self.current_wp_idx >= len(self.waypoints):
            return self._finish_spiral_or_start_cleanup(now_s, "Spiral coverage complete")

        # Navigate using the robot's geometric center so turning around the wheel axle keeps
        # desired headings strictly orthogonal to the square spiral (avoiding camera-offset tilt).
        rx_c, ry_c = self._robot_center_m()

        wp = self.waypoints[self.current_wp_idx]
        dx = wp.center_x_m - rx_c
        dy = wp.center_y_m - ry_c
        dist = math.hypot(dx, dy)

        target_tol = max(self.motion_cfg.position_tolerance_m, 0.07) if self.current_wp_idx < len(self.waypoints) - 1 else 0.05
        has_arrived = dist <= target_tol

        # HW4 past-waypoint projection check for intermediate waypoints
        if not has_arrived and 0 < self.current_wp_idx < len(self.waypoints) - 1:
            prev_wp = self.waypoints[self.current_wp_idx - 1]
            seg_dx = wp.center_x_m - prev_wp.center_x_m
            seg_dy = wp.center_y_m - prev_wp.center_y_m
            seg_len = math.hypot(seg_dx, seg_dy)
            if seg_len > 0.01:
                rob_dx = rx_c - prev_wp.center_x_m
                rob_dy = ry_c - prev_wp.center_y_m
                proj = (rob_dx * seg_dx + rob_dy * seg_dy) / seg_len
                perp = abs(rob_dx * seg_dy - rob_dy * seg_dx) / seg_len
                if proj >= (seg_len - target_tol) and perp <= 0.20:
                    has_arrived = True

        if has_arrived:
            self.log_event(
                now_s,
                "WAYPOINT_REACHED",
                f"Reached WP {self.current_wp_idx}/{len(self.waypoints) - 1} ({wp.description})",
            )
            self.current_wp_idx += 1
            if self.current_wp_idx >= len(self.waypoints):
                return self._finish_spiral_or_start_cleanup(now_s, "Spiral coverage complete")
            self._set_state(HW5State.COVERAGE_ORIENT, now_s, f"Advancing to WP {self.current_wp_idx}")
            wp = self.waypoints[self.current_wp_idx]

        # 4 & 5. Orient toward waypoint and drive forward with real-time hard wall guard
        directive, should_skip = self._orient_or_drive_toward(
            now_s,
            wp.center_x_m,
            wp.center_y_m,
            HW5State.COVERAGE_ORIENT,
            HW5State.COVERAGE_DRIVE,
            f"WP {self.current_wp_idx}/{len(self.waypoints) - 1}",
            self.current_wp_idx,
        )
        if should_skip:
            self.log_event(
                now_s,
                "BOUNDARY_SKIP_WP",
                f"Virtual boundary reached near WP {self.current_wp_idx}; advancing spiral",
            )
            self.current_wp_idx += 1
            if self.current_wp_idx >= len(self.waypoints):
                return self._finish_spiral_or_start_cleanup(now_s, "Spiral stopped safely at boundary")
            return MotionDirective("WAIT", 0.0, HW5State.COVERAGE_ORIENT, "Skipping boundary-blocked WP")

        assert directive is not None
        return directive


# =============================================================================
# ROS 2 Node
# =============================================================================

try:
    import rclpy
    from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, Twist
    from nav_msgs.msg import Path as NavPath
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from std_msgs.msg import ColorRGBA, String
    from visualization_msgs.msg import Marker, MarkerArray
    HAS_ROS2 = True
except ImportError:
    HAS_ROS2 = False
    Node = object
    ExternalShutdownException = Exception
    Point = PoseStamped = PoseWithCovarianceStamped = Twist = NavPath = ColorRGBA = String = Marker = MarkerArray = object


class HW5ControlNode(Node):
    """ROS 2 Node executing HW5 coverage coordination using HW4 safe motor primitives."""

    def __init__(self, node_name: str = "hw5_control"):
        super().__init__(node_name)
        self._declare_parameters()
        coverage_cfg, motion_cfg, start_cm, start_yaw_rad, output_dir, log_interval_s = self._load_configs()

        self.coordinator = HW5BehaviorCoordinator(
            coverage_cfg,
            motion_cfg,
            start_cm=start_cm,
            start_yaw_rad=start_yaw_rad,
        )
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.landmarks_file = str(self.get_parameter("landmarks_file").value)

        self.traj_csv_path = self.output_dir / "hw5_trajectory.csv"
        self.traj_txt_path = self.output_dir / "hw5_trajectory.txt"
        self.events_path = self.output_dir / "hw5_events.jsonl"
        self.traj_csv_path.write_text(
            "timestamp_s,x_cm,y_cm,yaw_rad,yaw_deg,sigma_pos_cm,sigma_theta_deg,"
            "state,waypoint_idx,target_x_cm,target_y_cm,pos_err_cm,heading_err_deg,"
            "coverage_pct,reachable_coverage_pct,visual_fresh,landmarks\n",
            encoding="utf-8",
        )
        self.traj_txt_path.write_text("", encoding="utf-8")
        self.events_path.write_text("", encoding="utf-8")
        self._flushed_event_idx = 0

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.state_pub = self.create_publisher(String, "/hw5/state", 10)
        self.planned_path_pub = self.create_publisher(NavPath, "/hw5/planned_spiral", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/hw5/coverage_markers", 10)

        self.pose_sub = self.create_subscription(PoseStamped, "/robot_pose", self.on_visual_pose, 10)
        self.slam_pose_sub = self.create_subscription(
            PoseWithCovarianceStamped, "/hw5/slam_pose", self.on_slam_pose, 10
        )
        self.slam_status_sub = self.create_subscription(String, "/hw5/slam_status", self.on_slam_status, 10)

        self.latest_slam_status: dict = {}
        self.lock = threading.Lock()
        self.running = True
        self._spiral_published = False
        self._last_snapshot_s = 0.0
        self._final_saved = False

        self.record_timer = self.create_timer(log_interval_s, self.record_telemetry_tick)
        self._before_mission_start()
        self.mission_thread = threading.Thread(target=self.run_mission, daemon=True)
        self.mission_thread.start()

        self.get_logger().info(
            f"HW5 Spiral Coverage Node started | workspace={coverage_cfg.workspace_width_cm:.0f}x"
            f"{coverage_cfg.workspace_height_cm:.0f} cm | spacing={coverage_cfg.resolved_spacing_cm:.1f} cm"
        )

    def _before_mission_start(self):
        """Hook for subclasses (e.g., cover-up mode) to seed state before the mission thread starts."""
        return

    def _default_param_overrides(self) -> Dict[str, object]:
        """Allow subclasses to override default parameter values cleanly."""
        return {}

    def _declare_parameters(self):
        overrides = self._default_param_overrides()

        def decl(name: str, default):
            self.declare_parameter(name, overrides.get(name, default))

        decl("landmarks_file", "config/hw5_landmarks.json")
        decl("workspace.width_cm", 300.0)
        decl("workspace.height_cm", 300.0)
        decl("workspace.center_x_cm", 150.0)
        decl("workspace.center_y_cm", 150.0)
        decl("workspace.start_x_cm", 150.0)
        decl("workspace.start_y_cm", 150.0)
        decl("workspace.start_yaw_deg", 90.0)
        decl("robot.width_cm", 16.0)
        decl("robot.length_cm", 19.0)
        decl("robot.camera_offset_from_center_cm", 9.5)
        decl("spiral.direction", "inward")
        decl("spiral.effective_width_cm", 16.0)
        decl("spiral.overlap_cm", 4.0)
        decl("spiral.spacing_cm", 0.0)
        decl("spiral.boundary_buffer_cm", 20.0)
        decl("spiral.hard_wall_margin_cm", 20.0)
        decl("spiral.confirm_center_move", True)
        decl("spiral.center_tolerance_m", 0.20)
        decl("coverage.cell_size_cm", 5.0)
        decl("coverage.completion_threshold_pct", 95.0)
        decl("coverage.stop_on_coverage_threshold", True)
        decl("coverage.cleanup_enabled", True)
        decl("coverage.cleanup_target_reachable_pct", 97.0)
        decl("coverage.max_cleanup_targets", 15)
        decl("slam.min_landmarks_for_init", 2)
        decl("slam.min_visual_updates_for_init", 3)
        decl("slam.max_pos_uncertainty_m", 0.35)
        decl("slam.max_heading_uncertainty_rad", 0.35)
        decl("slam.max_pose_age_s", 3.5)
        decl("motion.speed_mps", 0.28)
        decl("motion.max_forward_step_m", 0.40)
        decl("motion.turn_time_360_s", 4.8)
        decl("motion.turn_motor_power", 0.38)
        decl("motion.settle_time_s", 1.2)
        decl("motion.position_tolerance_m", 0.06)
        decl("motion.heading_tolerance_deg", 7.0)
        decl("motion.search_step_deg", 30.0)
        decl("motion.init_spin_step_deg", 30.0)
        decl("motion.init_spin_target_deg", 350.0)
        decl("motion.max_init_spin_deg", 720.0)
        decl("motion.max_turn_pulse_deg", 45.0)
        decl("output.output_dir", "hw5_results")
        decl("output.log_interval_s", 1.0)

    def _load_configs(self) -> Tuple[CoverageConfig, MotionConfig, Tuple[float, float], float, str, float]:
        cov_cfg = CoverageConfig(
            workspace_width_cm=float(self.get_parameter("workspace.width_cm").value),
            workspace_height_cm=float(self.get_parameter("workspace.height_cm").value),
            center_x_cm=float(self.get_parameter("workspace.center_x_cm").value),
            center_y_cm=float(self.get_parameter("workspace.center_y_cm").value),
            robot_width_cm=float(self.get_parameter("robot.width_cm").value),
            robot_length_cm=float(self.get_parameter("robot.length_cm").value),
            camera_offset_from_center_cm=float(self.get_parameter("robot.camera_offset_from_center_cm").value),
            effective_width_cm=float(self.get_parameter("spiral.effective_width_cm").value),
            spiral_direction=str(self.get_parameter("spiral.direction").value),
            overlap_cm=float(self.get_parameter("spiral.overlap_cm").value),
            spacing_cm=float(self.get_parameter("spiral.spacing_cm").value),
            boundary_buffer_cm=float(self.get_parameter("spiral.boundary_buffer_cm").value),
            hard_wall_margin_cm=float(self.get_parameter("spiral.hard_wall_margin_cm").value),
            cell_size_cm=float(self.get_parameter("coverage.cell_size_cm").value),
            completion_threshold_pct=float(self.get_parameter("coverage.completion_threshold_pct").value),
            stop_on_coverage_threshold=bool(self.get_parameter("coverage.stop_on_coverage_threshold").value),
            cleanup_enabled=bool(self.get_parameter("coverage.cleanup_enabled").value),
            cleanup_target_reachable_pct=float(self.get_parameter("coverage.cleanup_target_reachable_pct").value),
            max_cleanup_targets=int(self.get_parameter("coverage.max_cleanup_targets").value),
        )
        mot_cfg = MotionConfig(
            speed_mps=float(self.get_parameter("motion.speed_mps").value),
            max_forward_step_m=float(self.get_parameter("motion.max_forward_step_m").value),
            turn_time_360_s=float(self.get_parameter("motion.turn_time_360_s").value),
            turn_motor_power=float(self.get_parameter("motion.turn_motor_power").value),
            settle_time_s=float(self.get_parameter("motion.settle_time_s").value),
            position_tolerance_m=float(self.get_parameter("motion.position_tolerance_m").value),
            heading_tolerance_rad=math.radians(float(self.get_parameter("motion.heading_tolerance_deg").value)),
            search_step_deg=float(self.get_parameter("motion.search_step_deg").value),
            init_spin_step_deg=float(self.get_parameter("motion.init_spin_step_deg").value),
            init_spin_target_deg=float(self.get_parameter("motion.init_spin_target_deg").value),
            max_init_spin_deg=float(self.get_parameter("motion.max_init_spin_deg").value),
            max_turn_pulse_deg=float(self.get_parameter("motion.max_turn_pulse_deg").value),
            max_pose_age_s=float(self.get_parameter("slam.max_pose_age_s").value),
            max_pos_uncertainty_m=float(self.get_parameter("slam.max_pos_uncertainty_m").value),
            max_heading_uncertainty_rad=float(self.get_parameter("slam.max_heading_uncertainty_rad").value),
            min_landmarks_for_init=int(self.get_parameter("slam.min_landmarks_for_init").value),
            min_visual_updates_for_init=int(self.get_parameter("slam.min_visual_updates_for_init").value),
            confirm_center_move=bool(self.get_parameter("spiral.confirm_center_move").value),
            center_tolerance_m=float(self.get_parameter("spiral.center_tolerance_m").value),
        )
        start_cm = (
            float(self.get_parameter("workspace.start_x_cm").value),
            float(self.get_parameter("workspace.start_y_cm").value),
        )
        start_yaw_rad = math.radians(float(self.get_parameter("workspace.start_yaw_deg").value))
        output_dir = str(self.get_parameter("output.output_dir").value)
        log_interval_s = float(self.get_parameter("output.log_interval_s").value)
        return cov_cfg, mot_cfg, start_cm, start_yaw_rad, output_dir, log_interval_s

    def on_visual_pose(self, msg: PoseStamped):
        px = float(msg.pose.position.x)
        py = float(msg.pose.position.y)
        yaw = 2.0 * math.atan2(float(msg.pose.orientation.z), float(msg.pose.orientation.w))
        with self.lock:
            self.coordinator.update_visual_pose(px, py, yaw, time.monotonic())

    def on_slam_pose(self, msg: PoseWithCovarianceStamped):
        px = float(msg.pose.pose.position.x)
        py = float(msg.pose.pose.position.y)
        yaw = 2.0 * math.atan2(float(msg.pose.pose.orientation.z), float(msg.pose.pose.orientation.w))
        cov = msg.pose.covariance
        sigma_pos = math.sqrt(max(0.0, float(cov[0])) + max(0.0, float(cov[7])))
        sigma_theta = math.sqrt(max(0.0, float(cov[35])))
        with self.lock:
            self.coordinator.current_x_m = px
            self.coordinator.current_y_m = py
            self.coordinator.current_yaw_rad = wrap_angle(yaw)
            self.coordinator.sigma_pos_m = sigma_pos
            self.coordinator.sigma_theta_rad = sigma_theta

    def on_slam_status(self, msg: String):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        now = time.monotonic()
        with self.lock:
            self.latest_slam_status = data
            self.coordinator.update_slam_state(
                x_m=float(data.get("x_m", self.coordinator.current_x_m)),
                y_m=float(data.get("y_m", self.coordinator.current_y_m)),
                yaw_rad=float(data.get("theta_rad", self.coordinator.current_yaw_rad)),
                sigma_pos_m=float(data.get("sigma_pos_m", self.coordinator.sigma_pos_m)),
                sigma_theta_rad=float(data.get("sigma_theta_rad", self.coordinator.sigma_theta_rad)),
                pose_initialized=bool(data.get("pose_initialized", False)),
                surveyed=bool(data.get("surveyed", False)),
                observed_landmarks=int(data.get("observed_landmarks", 0)),
                total_visual_updates=int(data.get("total_visual_updates", 0)),
                now_s=now,
                update_visual_time=False,
            )

    def stop_robot(self):
        if rclpy.ok():
            try:
                self.cmd_pub.publish(Twist())
            except Exception:
                pass

    def execute_turn(self, angle_rad: float):
        """Reuse HW4 safe-run calibrated rotation with damping scale & settled visual wait."""
        if abs(angle_rad) < math.radians(3.0) or not self.running:
            return
        direction = 1.0 if angle_rad > 0 else -1.0
        abs_angle = abs(angle_rad)
        if abs_angle < math.radians(25.0):
            damping_scale = 0.85
        elif abs_angle < math.radians(45.0):
            damping_scale = 0.90
        else:
            damping_scale = 0.95

        turn_rate = self.coordinator.motion_cfg.turn_rate_radps
        duration = (abs_angle * damping_scale) / turn_rate

        twist = Twist()
        twist.angular.z = float(direction * turn_rate)
        end_time = time.monotonic() + duration
        while time.monotonic() < end_time and self.running and rclpy.ok():
            self.cmd_pub.publish(twist)
            time.sleep(0.04)

        self.stop_robot()
        stop_time = time.monotonic()
        post_drain_time = stop_time + 0.45
        time.sleep(self.coordinator.motion_cfg.settle_time_s)
        wait_deadline = time.monotonic() + 1.2
        while time.monotonic() < wait_deadline and self.running and rclpy.ok():
            with self.lock:
                if self.coordinator.last_visual_time_s >= post_drain_time:
                    break
            time.sleep(0.05)

    def execute_drive(self, distance_m: float):
        """Reuse HW4 safe-run bounded forward segment with settled visual wait."""
        if distance_m <= 0.01 or not self.running:
            return
        step = min(distance_m, self.coordinator.motion_cfg.max_forward_step_m)
        speed = self.coordinator.motion_cfg.speed_mps
        duration = step / speed

        twist = Twist()
        twist.linear.x = float(speed)
        end_time = time.monotonic() + duration
        while time.monotonic() < end_time and self.running and rclpy.ok():
            self.cmd_pub.publish(twist)
            time.sleep(0.04)

        self.stop_robot()
        stop_time = time.monotonic()
        post_drain_time = stop_time + 0.45
        time.sleep(self.coordinator.motion_cfg.settle_time_s)
        wait_deadline = time.monotonic() + 1.2
        while time.monotonic() < wait_deadline and self.running and rclpy.ok():
            with self.lock:
                if self.coordinator.last_visual_time_s >= post_drain_time:
                    break
            time.sleep(0.05)

    def recover_localization(self) -> bool:
        """HW4 safe-run 30-degree incremental search recovery until reliable SLAM pose returns."""
        self.stop_robot()
        with self.lock:
            self.coordinator.recovery_attempts += 1
            self.coordinator.log_event(time.monotonic(), "RECOVERY_START", "Stopping to reacquire AprilTags")

        stop_time = time.monotonic()
        time.sleep(self.coordinator.motion_cfg.settle_time_s)
        wait_deadline = time.monotonic() + 1.5
        while time.monotonic() < wait_deadline and self.running and rclpy.ok():
            with self.lock:
                ok, _ = self.coordinator.is_pose_reliable(time.monotonic())
                if ok and self.coordinator.last_visual_time_s >= stop_time:
                    self.coordinator.log_event(time.monotonic(), "RECOVERY_SUCCESS", "Reacquired without turning")
                    return True
            time.sleep(0.05)

        step_rad = math.radians(self.coordinator.motion_cfg.search_step_deg)
        step = 1
        while self.running and rclpy.ok():
            self.get_logger().info(f"[Recovery step {step}] Turning {self.coordinator.motion_cfg.search_step_deg:.0f} deg")
            turn_start = time.monotonic()
            self.execute_turn(step_rad)
            with self.lock:
                ok, _ = self.coordinator.is_pose_reliable(time.monotonic())
                if ok and self.coordinator.last_visual_time_s >= turn_start:
                    self.coordinator.log_event(time.monotonic(), "RECOVERY_SUCCESS", f"Recovered after {step} turns")
                    return True
            step += 1
            if step > 24:
                self.get_logger().warn("Still searching for AprilTags after 2 full sweeps...", throttle_duration_sec=3.0)
                time.sleep(1.0)
        return False

    def run_mission(self):
        time.sleep(1.0)
        self.get_logger().info("HW5 Mission thread active. Waiting for SLAM initialization...")

        while self.running and rclpy.ok():
            now_s = time.monotonic()
            with self.lock:
                directive = self.coordinator.step(now_s)
                if not self._spiral_published and self.coordinator.waypoints:
                    self._publish_planned_spiral(self.coordinator.waypoints)
                    self._spiral_published = True

            if directive.action == "DONE" or directive.action == "STOP":
                self.stop_robot()
                self.get_logger().info("=" * 60)
                self.get_logger().info(f"MISSION {directive.state.value}: {directive.status}")
                self.get_logger().info("=" * 60)
                self.save_final_results()
                self.running = False
                try:
                    rclpy.try_shutdown()
                except Exception:
                    pass
                break
            elif directive.action == "WAIT":
                time.sleep(0.15)
            elif directive.action == "RECOVER":
                self.get_logger().warn(f"[{directive.state.value}] {directive.status}")
                self.recover_localization()
            elif directive.action == "TURN":
                self.get_logger().info(f"[{directive.state.value}] {directive.status}")
                if abs(directive.value) < math.radians(3.0):
                    time.sleep(0.05)
                else:
                    self.execute_turn(directive.value)
            elif directive.action == "DRIVE":
                self.get_logger().info(f"[{directive.state.value}] {directive.status}")
                if directive.value <= 0.01:
                    time.sleep(0.05)
                else:
                    self.execute_drive(directive.value)

        self.stop_robot()

    def record_telemetry_tick(self):
        now_s = time.monotonic()
        with self.lock:
            c = self.coordinator
            x_cm = c.current_x_m * 100.0
            y_cm = c.current_y_m * 100.0
            yaw_rad = c.current_yaw_rad
            yaw_deg = math.degrees(yaw_rad)
            sigma_pos_cm = c.sigma_pos_m * 100.0
            sigma_theta_deg = math.degrees(c.sigma_theta_rad)
            state_str = c.state.value
            wp_idx = c.current_wp_idx
            tx_m, ty_m = c.current_target_xy_m()
            tx_cm, ty_cm = tx_m * 100.0, ty_m * 100.0
            pos_err_cm = math.hypot(tx_cm - x_cm, ty_cm - y_cm)
            desired_yaw = math.atan2(ty_m - c.current_y_m, tx_m - c.current_x_m) if pos_err_cm > 1.0 else yaw_rad
            heading_err_deg = math.degrees(wrap_angle(desired_yaw - yaw_rad))
            cov_pct = c.tracker.coverage_percentage
            reach_cov_pct = c.tracker.reachable_coverage_percentage
            fresh = int(c.is_pose_fresh(now_s))
            n_lm = c.observed_landmarks

            new_events = c.events[self._flushed_event_idx:]
            self._flushed_event_idx = len(c.events)

        try:
            with open(self.traj_txt_path, "a", encoding="utf-8") as f:
                f.write(f"({x_cm:.2f}, {y_cm:.2f})\n")
            with open(self.traj_csv_path, "a", encoding="utf-8") as f:
                f.write(
                    f"{now_s:.2f},{x_cm:.2f},{y_cm:.2f},{yaw_rad:.4f},{yaw_deg:.2f},"
                    f"{sigma_pos_cm:.2f},{sigma_theta_deg:.2f},{state_str},{wp_idx},"
                    f"{tx_cm:.2f},{ty_cm:.2f},{pos_err_cm:.2f},{heading_err_deg:.2f},"
                    f"{cov_pct:.2f},{reach_cov_pct:.2f},{fresh},{n_lm}\n"
                )
            if new_events:
                with open(self.events_path, "a", encoding="utf-8") as f:
                    for ev in new_events:
                        f.write(json.dumps(ev) + "\n")
        except Exception:
            pass

        st_msg = String()
        st_msg.data = json.dumps({
            "state": state_str,
            "waypoint_idx": wp_idx,
            "coverage_pct": round(cov_pct, 2),
            "reachable_coverage_pct": round(reach_cov_pct, 2),
            "x_cm": round(x_cm, 2),
            "y_cm": round(y_cm, 2),
            "yaw_deg": round(yaw_deg, 2),
            "landmarks": n_lm,
        })
        if rclpy.ok():
            try:
                self.state_pub.publish(st_msg)
                self._publish_coverage_markers()
            except Exception:
                pass

        # Periodically persist coverage grid and summary so plots stay up to date even on Ctrl-C
        if now_s - self._last_snapshot_s >= 10.0:
            self._last_snapshot_s = now_s
            self._save_grid_and_summary()

    def _save_grid_and_summary(self):
        try:
            with self.lock:
                c = self.coordinator
                c.tracker.save_npz(str(self.output_dir / "hw5_coverage_grid.npz"), c.waypoints)
                guarantee = CoverageGuaranteeAnalyzer.analyze(c.coverage_cfg, c.waypoints, c.tracker)
                summary = {
                    "final_state": c.state.value,
                    "reason": c.stop_reason,
                    "coverage_pct": round(c.tracker.coverage_percentage, 2),
                    "reachable_coverage_pct": round(c.tracker.reachable_coverage_percentage, 2),
                    "sweep_zone_coverage_pct": round(c.tracker.sweep_zone_coverage_percentage, 2),
                    "spiral_end_coverage_pct": c.spiral_end_coverage_pct,
                    "spiral_end_reachable_pct": c.spiral_end_reachable_pct,
                    "cleanup_targets_visited": c.cleanup_targets_visited,
                    "covered_cells": c.tracker.covered_cells,
                    "total_cells": c.tracker.total_cells,
                    "observed_landmarks": c.observed_landmarks,
                    "recovery_attempts": c.recovery_attempts,
                    "boundary_clamps": c.boundary_clamps,
                    "guarantee_analysis": guarantee,
                }
                (self.output_dir / "hw5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _publish_planned_spiral(self, waypoints: List[SpiralWaypoint]):
        nav_path = NavPath()
        nav_path.header.frame_id = "map"
        nav_path.header.stamp = self.get_clock().now().to_msg()
        for wp in waypoints:
            ps = PoseStamped()
            ps.header = nav_path.header
            ps.pose.position.x = wp.x_m
            ps.pose.position.y = wp.y_m
            ps.pose.orientation.z = math.sin(wp.heading_rad / 2.0)
            ps.pose.orientation.w = math.cos(wp.heading_rad / 2.0)
            nav_path.poses.append(ps)
        self.planned_path_pub.publish(nav_path)

    def _publish_coverage_markers(self):
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        with self.lock:
            c = self.coordinator
            ws = c.planner.workspace
            covered = c.tracker.covered.copy()
            xc = c.tracker.x_centers
            yc = c.tracker.y_centers
            cell_m = c.tracker.cell_size_cm / 100.0
            sweep_margin_m = c.coverage_cfg.hard_wall_margin_cm / 100.0
            corners = c.boundary_monitor.footprint_corners(
                c.current_x_m * 100.0, c.current_y_m * 100.0, c.current_yaw_rad
            )

        # Workspace boundary LINE_STRIP
        b_marker = Marker()
        b_marker.header.frame_id = "map"
        b_marker.header.stamp = stamp
        b_marker.ns = "hw5_boundary"
        b_marker.id = 0
        b_marker.type = Marker.LINE_STRIP
        b_marker.action = Marker.ADD
        b_marker.scale.x = 0.03
        b_marker.color = ColorRGBA(r=0.1, g=0.2, b=0.8, a=1.0)
        for bx, by in [
            (ws.x_min / 100, ws.y_min / 100),
            (ws.x_max / 100, ws.y_min / 100),
            (ws.x_max / 100, ws.y_max / 100),
            (ws.x_min / 100, ws.y_max / 100),
            (ws.x_min / 100, ws.y_min / 100),
        ]:
            b_marker.points.append(Point(x=bx, y=by, z=0.01))
        arr.markers.append(b_marker)

        # Inner sweep zone boundary LINE_STRIP (e.g. 2.6 x 2.6 m centered in 3 x 3 m workspace)
        if sweep_margin_m > 0.0 and (ws.x_max / 100.0 - 2.0 * sweep_margin_m) > 0.0:
            s_marker = Marker()
            s_marker.header.frame_id = "map"
            s_marker.header.stamp = stamp
            s_marker.ns = "hw5_sweep_boundary"
            s_marker.id = 3
            s_marker.type = Marker.LINE_STRIP
            s_marker.action = Marker.ADD
            s_marker.scale.x = 0.025
            s_marker.color = ColorRGBA(r=0.85, g=0.47, b=0.02, a=1.0)
            sx0, sx1 = ws.x_min / 100.0 + sweep_margin_m, ws.x_max / 100.0 - sweep_margin_m
            sy0, sy1 = ws.y_min / 100.0 + sweep_margin_m, ws.y_max / 100.0 - sweep_margin_m
            for bx, by in [(sx0, sy0), (sx1, sy0), (sx1, sy1), (sx0, sy1), (sx0, sy0)]:
                s_marker.points.append(Point(x=bx, y=by, z=0.015))
            arr.markers.append(s_marker)

        # Robot footprint LINE_STRIP
        f_marker = Marker()
        f_marker.header.frame_id = "map"
        f_marker.header.stamp = stamp
        f_marker.ns = "hw5_footprint"
        f_marker.id = 1
        f_marker.type = Marker.LINE_STRIP
        f_marker.action = Marker.ADD
        f_marker.scale.x = 0.025
        f_marker.color = ColorRGBA(r=0.9, g=0.1, b=0.1, a=1.0)
        for cx, cy in corners + [corners[0]]:
            f_marker.points.append(Point(x=cx / 100.0, y=cy / 100.0, z=0.03))
        arr.markers.append(f_marker)

        # Covered cells CUBE_LIST
        c_marker = Marker()
        c_marker.header.frame_id = "map"
        c_marker.header.stamp = stamp
        c_marker.ns = "hw5_covered_cells"
        c_marker.id = 2
        c_marker.type = Marker.CUBE_LIST
        c_marker.action = Marker.ADD
        c_marker.scale.x = cell_m * 0.9
        c_marker.scale.y = cell_m * 0.9
        c_marker.scale.z = 0.005
        c_marker.color = ColorRGBA(r=0.2, g=0.8, b=0.45, a=0.45)
        ys, xs = covered.nonzero()
        for yi, xi in zip(ys, xs):
            c_marker.points.append(Point(x=float(xc[xi] / 100.0), y=float(yc[yi] / 100.0), z=0.0))
        arr.markers.append(c_marker)
        self.marker_pub.publish(arr)

    def save_final_results(self):
        if self._final_saved:
            return
        self._final_saved = True
        self.record_telemetry_tick()
        self._save_grid_and_summary()

        prior_dir = getattr(self, "_prior_dir_for_plots", None)
        try:
            from robot_testing.hw5_visualization import render_hw5_report_plots
            render_hw5_report_plots(
                output_dir=str(self.output_dir),
                landmarks_config_path=self.landmarks_file,
                prior_dir=prior_dir,
            )
            self.get_logger().info(f"Saved HW5 results and plots in {self.output_dir}/")
        except Exception as e:
            # Fallback to workspace .venv if system ROS python lacks matplotlib
            venv_py = Path(__file__).resolve().parent.parent / ".venv/bin/python"
            if venv_py.exists():
                import subprocess
                cmd = [
                    str(venv_py), "-m", "robot_testing.hw5_visualization",
                    "--output-dir", str(self.output_dir),
                    "--landmarks-config", self.landmarks_file,
                ]
                if prior_dir:
                    cmd.extend(["--prior-dir", str(prior_dir)])
                try:
                    subprocess.run(
                        cmd,
                        check=True,
                        timeout=20,
                    )
                    self.get_logger().info(f"Saved HW5 plots via .venv in {self.output_dir}/")
                    return
                except Exception:
                    pass
            self.get_logger().warn(f"Failed to render final plots automatically: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = HW5ControlNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.running = False
        try:
            node.stop_robot()
        except Exception:
            pass
        node.save_final_results()
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:
                pass


if __name__ == "__main__":
    main()
