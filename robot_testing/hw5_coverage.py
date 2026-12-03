"""HW5 Square-Spiral Coverage Planner, 2D Coverage Grid, Boundary Monitor, and Guarantee Analysis.

Coordinates & Physical Robot Geometry (reusing HW4 RobotFootprint / Workspace):
- Workspace default: 300.0 x 300.0 cm ([0, 300] x [0, 300] cm), center (150, 150) cm.
- Robot size: 16.0 x 16.0 cm square.
- Camera reference point: middle of the top (front) edge of the robot.
  In robot body frame: camera is at (0, 0), front edge at X_body = 0,
  rear edge at X_body = -16 cm, lateral edges at Y_body = +/- 8 cm,
  geometric center at X_body = -8 cm, Y_body = 0 cm.
"""

from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from robot_testing.voronoi_planner import RobotFootprint, Workspace


@dataclass(frozen=True)
class CoverageConfig:
    """Configurable workspace, robot footprint, and spiral coverage settings (cm)."""
    workspace_width_cm: float = 300.0
    workspace_height_cm: float = 300.0
    center_x_cm: float = 150.0
    center_y_cm: float = 150.0
    robot_width_cm: float = 16.0
    robot_length_cm: float = 19.0
    camera_offset_from_center_cm: float = 9.5
    effective_width_cm: float = 16.0
    overlap_cm: float = 4.0
    spacing_cm: float = 0.0  # <= 0 uses (effective_width_cm - overlap_cm)
    boundary_buffer_cm: float = 20.0
    hard_wall_margin_cm: float = 20.0
    cell_size_cm: float = 5.0
    completion_threshold_pct: float = 85.0
    stop_on_coverage_threshold: bool = True
    cleanup_enabled: bool = True
    cleanup_target_reachable_pct: float = 97.0
    max_cleanup_targets: int = 15
    spiral_direction: str = "inward"

    @property
    def resolved_spacing_cm(self) -> float:
        if self.spacing_cm > 0.0:
            return float(self.spacing_cm)
        return max(2.0, float(self.effective_width_cm) - float(self.overlap_cm))

    @property
    def center_turn_radius_cm(self) -> float:
        """Circumscribed radius around robot geometric center (11.31 cm for 16x16)."""
        return math.hypot(self.robot_width_cm / 2.0, self.robot_length_cm / 2.0)

    @property
    def center_boundary_margin_cm(self) -> float:
        """Minimum safe distance from robot geometric center to any wall during 90/360 deg turns."""
        return self.center_turn_radius_cm + self.boundary_buffer_cm


@dataclass(frozen=True)
class SpiralWaypoint:
    """Single waypoint along the expanding square spiral.

    (x_cm, y_cm) is the target position for the CAMERA reference point (front-edge center),
    while (center_x_cm, center_y_cm) is the corresponding robot geometric center.
    """
    index: int
    x_cm: float
    y_cm: float
    center_x_cm: float
    center_y_cm: float
    heading_rad: float
    leg_index: int
    description: str

    @property
    def x_m(self) -> float:
        return self.x_cm / 100.0

    @property
    def y_m(self) -> float:
        return self.y_cm / 100.0

    @property
    def center_x_m(self) -> float:
        return self.center_x_cm / 100.0

    @property
    def center_y_m(self) -> float:
        return self.center_y_cm / 100.0


class BoundaryMonitor:
    """Virtual workspace boundary monitor accounting for robot footprint and camera offset."""

    def __init__(self, workspace: Workspace, footprint: RobotFootprint, safety_margin_cm: float = 1.0):
        self.workspace = workspace
        self.footprint = footprint
        self.safety_margin_cm = float(safety_margin_cm)

    def footprint_corners(self, x_cam_cm: float, y_cam_cm: float, theta_rad: float) -> List[Tuple[float, float]]:
        return self.footprint.world_corners(x_cam_cm, y_cam_cm, theta_rad)

    def min_wall_clearance_cm(self, x_cam_cm: float, y_cam_cm: float, theta_rad: float) -> float:
        corners = self.footprint_corners(x_cam_cm, y_cam_cm, theta_rad)
        return min(self.workspace.distance_to_boundary(cx, cy) for cx, cy in corners)

    def is_within_workspace(
        self,
        x_cam_cm: float,
        y_cam_cm: float,
        theta_rad: float,
        margin_cm: Optional[float] = None,
    ) -> bool:
        m = self.safety_margin_cm if margin_cm is None else float(margin_cm)
        corners = self.footprint_corners(x_cam_cm, y_cam_cm, theta_rad)
        return all(self.workspace.contains_point(cx, cy, margin=m) for cx, cy in corners)

    def safe_forward_distance_cm(
        self,
        x_cam_cm: float,
        y_cam_cm: float,
        theta_rad: float,
        desired_dist_cm: float,
        margin_cm: Optional[float] = None,
    ) -> float:
        """Clamp forward travel so the 16x19 cm robot footprint never crosses a virtual wall.

        If the footprint is already slightly past margin (e.g. from SLAM jump or overshoot),
        still allow driving forward if doing so moves away from the violated boundary.
        """
        m = self.safety_margin_cm if margin_cm is None else float(margin_cm)
        if desired_dist_cm <= 0.0:
            return 0.0

        cur_clear = self.min_wall_clearance_cm(x_cam_cm, y_cam_cm, theta_rad)
        c = math.cos(theta_rad)
        s = math.sin(theta_rad)

        # If already inside the safety margin (cur_clear < m):
        # - Near the physical wall (< 5 cm), require a steep inward escape (>= 0.35 * d_probe).
        # - Inside the wider virtual sweep buffer (>= 5 cm), permit non-worsening / inward motion
        #   so corner transitions can still align and run along the perimeter leg.
        if cur_clear < m:
            d_probe = min(4.0, float(desired_dist_cm))
            probe_clear = self.min_wall_clearance_cm(x_cam_cm + d_probe * c, y_cam_cm + d_probe * s, theta_rad)
            min_gain = max(0.05, 0.35 * d_probe) if cur_clear < 5.0 else -0.02
            if probe_clear < cur_clear + min_gain:
                return 0.0
            best_d = 0.0
            n_steps = 20
            for i in range(1, n_steps + 1):
                d_try = float(desired_dist_cm) * (i / n_steps)
                c_try = self.min_wall_clearance_cm(x_cam_cm + d_try * c, y_cam_cm + d_try * s, theta_rad)
                req_clear = m if best_d > 0.0 and self.min_wall_clearance_cm(x_cam_cm + best_d * c, y_cam_cm + best_d * s, theta_rad) >= m else cur_clear
                if c_try >= req_clear:
                    best_d = d_try
                else:
                    break
            return float(best_d)

        if self.is_within_workspace(
            x_cam_cm + desired_dist_cm * c,
            y_cam_cm + desired_dist_cm * s,
            theta_rad,
            margin_cm=m,
        ):
            return float(desired_dist_cm)

        lo, hi = 0.0, float(desired_dist_cm)
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            if self.is_within_workspace(x_cam_cm + mid * c, y_cam_cm + mid * s, theta_rad, margin_cm=m):
                lo = mid
            else:
                hi = mid
        return lo


class SquareSpiralPlanner:
    """Generates an outward expanding square-spiral path adapted to workspace bounds."""

    CARDINAL_DIRS: Tuple[Tuple[float, float, float, str], ...] = (
        (1.0, 0.0, 0.0, "+X (East)"),
        (0.0, 1.0, math.pi / 2.0, "+Y (North)"),
        (-1.0, 0.0, math.pi, "-X (West)"),
        (0.0, -1.0, -math.pi / 2.0, "-Y (South)"),
    )

    def __init__(self, config: CoverageConfig):
        self.config = config
        self.workspace = Workspace(0.0, config.workspace_width_cm, 0.0, config.workspace_height_cm)
        self.footprint = RobotFootprint(config.robot_width_cm, config.robot_length_cm)
        self.boundary_monitor = BoundaryMonitor(
            self.workspace,
            self.footprint,
            safety_margin_cm=max(0.5, config.boundary_buffer_cm),
        )

    def safe_center_bounds_cm(self) -> Tuple[float, float, float, float]:
        """Return (x_min, x_max, y_min, y_max) bounds for the robot geometric center."""
        m = self.config.center_boundary_margin_cm
        x_min = self.workspace.x_min + m
        x_max = self.workspace.x_max - m
        y_min = self.workspace.y_min + m
        y_max = self.workspace.y_max - m
        if x_min >= x_max or y_min >= y_max:
            raise ValueError(
                f"Workspace ({self.workspace.width} x {self.workspace.height} cm) is too small "
                f"for safe center margin {m:.2f} cm"
            )
        return x_min, x_max, y_min, y_max

    def center_to_camera(self, cx_cm: float, cy_cm: float, heading_rad: float) -> Tuple[float, float]:
        d = self.config.camera_offset_from_center_cm
        return cx_cm + d * math.cos(heading_rad), cy_cm + d * math.sin(heading_rad)

    def camera_to_center(self, x_cam_cm: float, y_cam_cm: float, heading_rad: float) -> Tuple[float, float]:
        d = self.config.camera_offset_from_center_cm
        return x_cam_cm - d * math.cos(heading_rad), y_cam_cm - d * math.sin(heading_rad)

    def generate(
        self,
        start_camera_pose_cm: Optional[Tuple[float, float, float]] = None,
    ) -> List[SpiralWaypoint]:
        """Generate square-spiral waypoints in camera-reference coordinates."""
        if str(self.config.spiral_direction).lower() == "outward":
            return self._generate_outward(start_camera_pose_cm)
        return self._generate_inward(start_camera_pose_cm)

    def _generate_inward(
        self,
        start_camera_pose_cm: Optional[Tuple[float, float, float]] = None,
    ) -> List[SpiralWaypoint]:
        """Start at center, drive straight to top-edge center, turn 90 deg, and spiral inward."""
        sx_min, sx_max, sy_min, sy_max = self.safe_center_bounds_cm()
        spacing = self.config.resolved_spacing_cm

        if start_camera_pose_cm is not None:
            scx, scy = self.camera_to_center(*start_camera_pose_cm)
            start_cx = float(np.clip(scx, sx_min, sx_max))
            start_cy = float(np.clip(scy, sy_min, sy_max))
        else:
            start_cx = float(np.clip(self.config.center_x_cm, sx_min, sx_max))
            start_cy = float(np.clip(self.config.center_y_cm, sy_min, sy_max))

        cam_x0, cam_y0 = self.center_to_camera(start_cx, start_cy, math.pi / 2.0)
        waypoints: List[SpiralWaypoint] = [
            SpiralWaypoint(
                index=0,
                x_cm=cam_x0,
                y_cm=cam_y0,
                center_x_cm=start_cx,
                center_y_cm=start_cy,
                heading_rad=math.pi / 2.0,
                leg_index=0,
                description="Spiral Start (Center)",
            )
        ]

        # Transit leg: drive straight ahead (+Y) from center to top-edge center of safe sweep bounds
        cx, cy = start_cx, sy_max
        dx_top, dy_top = cx - start_cx, cy - start_cy
        dist_top = math.hypot(dx_top, dy_top)
        heading_top = math.atan2(dy_top, dx_top) if dist_top > 1e-3 else math.pi / 2.0
        cam_top_x, cam_top_y = self.center_to_camera(cx, cy, heading_top)
        waypoints.append(
            SpiralWaypoint(
                index=len(waypoints),
                x_cm=cam_top_x,
                y_cm=cam_top_y,
                center_x_cm=cx,
                center_y_cm=cy,
                heading_rad=heading_top,
                leg_index=1,
                description=f"Transit to Top-Edge Center ({dist_top:.1f} cm)",
            )
        )

        # Turn 90 deg CCW (-X, West) and spiral inward CCW: -X -> -Y -> +X -> +Y
        bx_min, bx_max = sx_min, sx_max
        by_min, by_max = sy_min, sy_max
        dir_idx = 2  # -X (West)
        leg = 1
        max_legs = 500
        no_move_streak = 0

        while leg < max_legs and no_move_streak < 2:
            _, _, heading, dir_label = self.CARDINAL_DIRS[dir_idx]
            nx, ny = cx, cy
            if dir_idx == 0:  # +X along bottom
                if bx_max > cx + 1.0:
                    nx = bx_max
                by_min += spacing
            elif dir_idx == 1:  # +Y along right
                if by_max > cy + 1.0:
                    ny = by_max
                bx_max -= spacing
            elif dir_idx == 2:  # -X along top
                if bx_min < cx - 1.0:
                    nx = bx_min
                # First leg only covers left half [sx_min .. start_cx]; keep by_max so right half is swept after +Y
                if leg > 1:
                    by_max -= spacing
            elif dir_idx == 3:  # -Y along left
                if by_min < cy - 1.0:
                    ny = by_min
                bx_min += spacing

            moved = math.hypot(nx - cx, ny - cy)
            if moved >= 1.0:
                cam_x, cam_y = self.center_to_camera(nx, ny, heading)
                if not self.boundary_monitor.is_within_workspace(cam_x, cam_y, heading, margin_cm=0.1):
                    dx_u = 1.0 if nx > cx else (-1.0 if nx < cx else 0.0)
                    dy_u = 1.0 if ny > cy else (-1.0 if ny < cy else 0.0)
                    safe_d = self.boundary_monitor.safe_forward_distance_cm(
                        *self.center_to_camera(cx, cy, heading), heading, moved, margin_cm=0.5
                    )
                    nx = cx + dx_u * safe_d
                    ny = cy + dy_u * safe_d
                    cam_x, cam_y = self.center_to_camera(nx, ny, heading)

                waypoints.append(
                    SpiralWaypoint(
                        index=len(waypoints),
                        x_cm=cam_x,
                        y_cm=cam_y,
                        center_x_cm=nx,
                        center_y_cm=ny,
                        heading_rad=heading,
                        leg_index=leg + 1,
                        description=f"Inward Leg {leg} {dir_label} ({moved:.1f} cm)",
                    )
                )
                cx, cy = nx, ny
                no_move_streak = 0
            else:
                no_move_streak += 1

            leg += 1
            dir_idx = (dir_idx + 1) % 4

        return waypoints

    def _generate_outward(
        self,
        start_camera_pose_cm: Optional[Tuple[float, float, float]] = None,
    ) -> List[SpiralWaypoint]:
        """Generate outward square-spiral waypoints in camera-reference coordinates."""
        sx_min, sx_max, sy_min, sy_max = self.safe_center_bounds_cm()
        spacing = self.config.resolved_spacing_cm

        if start_camera_pose_cm is not None:
            scx, scy = self.camera_to_center(*start_camera_pose_cm)
            cx = float(np.clip(scx, sx_min, sx_max))
            cy = float(np.clip(scy, sy_min, sy_max))
        else:
            cx = float(np.clip(self.config.center_x_cm, sx_min, sx_max))
            cy = float(np.clip(self.config.center_y_cm, sy_min, sy_max))

        # Initial start waypoint (camera shifted ahead along initial +X heading)
        cam_x0, cam_y0 = self.center_to_camera(cx, cy, 0.0)
        waypoints: List[SpiralWaypoint] = [
            SpiralWaypoint(
                index=0,
                x_cm=cam_x0,
                y_cm=cam_y0,
                center_x_cm=cx,
                center_y_cm=cy,
                heading_rad=0.0,
                leg_index=0,
                description="Spiral Start (Center)",
            )
        ]

        hit_bounds = [False, False, False, False]  # +X, +Y, -X, -Y
        outer_swept = [False, False, False, False]  # bottom(+X), right(+Y), top(-X), left(-Y)
        leg = 0
        dir_idx = 0
        step_units = 1
        max_legs = 500
        no_move_streak = 0

        while leg < max_legs and not (all(hit_bounds) and all(outer_swept)) and no_move_streak < 4:
            dx_u, dy_u, heading, dir_label = self.CARDINAL_DIRS[dir_idx]
            seg_len = step_units * spacing

            raw_nx = cx + dx_u * seg_len
            raw_ny = cy + dy_u * seg_len

            nx = float(np.clip(raw_nx, sx_min, sx_max))
            ny = float(np.clip(raw_ny, sy_min, sy_max))

            if dir_idx == 0 and raw_nx >= sx_max - 1e-6:
                hit_bounds[0] = True
                if cy <= sy_min + 1e-6:
                    outer_swept[0] = True
            elif dir_idx == 1 and raw_ny >= sy_max - 1e-6:
                hit_bounds[1] = True
                if cx >= sx_max - 1e-6:
                    outer_swept[1] = True
            elif dir_idx == 2 and raw_nx <= sx_min + 1e-6:
                hit_bounds[2] = True
                if cy >= sy_max - 1e-6:
                    outer_swept[2] = True
            elif dir_idx == 3 and raw_ny <= sy_min + 1e-6:
                hit_bounds[3] = True
                if cx <= sx_min + 1e-6:
                    outer_swept[3] = True

            moved = math.hypot(nx - cx, ny - cy)
            if moved >= 1.0:
                cam_x, cam_y = self.center_to_camera(nx, ny, heading)
                # Verify footprint stays strictly within workspace at the endpoint
                if not self.boundary_monitor.is_within_workspace(cam_x, cam_y, heading, margin_cm=0.1):
                    safe_d = self.boundary_monitor.safe_forward_distance_cm(
                        *self.center_to_camera(cx, cy, heading), heading, moved, margin_cm=0.5
                    )
                    nx = cx + dx_u * safe_d
                    ny = cy + dy_u * safe_d
                    cam_x, cam_y = self.center_to_camera(nx, ny, heading)

                waypoints.append(
                    SpiralWaypoint(
                        index=len(waypoints),
                        x_cm=cam_x,
                        y_cm=cam_y,
                        center_x_cm=nx,
                        center_y_cm=ny,
                        heading_rad=heading,
                        leg_index=leg + 1,
                        description=f"Leg {leg + 1} {dir_label} ({moved:.1f} cm)",
                    )
                )
                cx, cy = nx, ny
                no_move_streak = 0
            else:
                no_move_streak += 1

            leg += 1
            dir_idx = (dir_idx + 1) % 4
            if leg % 2 == 0:
                step_units += 1

        return waypoints


class CoverageTracker:
    """2D occupancy grid tracking cells swept by the oriented 16x16 cm robot footprint."""

    def __init__(self, config: CoverageConfig):
        self.config = config
        self.cell_size_cm = float(config.cell_size_cm)
        self.nx = max(1, int(math.ceil(config.workspace_width_cm / self.cell_size_cm)))
        self.ny = max(1, int(math.ceil(config.workspace_height_cm / self.cell_size_cm)))

        self.x_centers = (np.arange(self.nx, dtype=float) + 0.5) * self.cell_size_cm
        self.y_centers = (np.arange(self.ny, dtype=float) + 0.5) * self.cell_size_cm
        self.grid_x, self.grid_y = np.meshgrid(self.x_centers, self.y_centers)  # shape (ny, nx)

        self.covered = np.zeros((self.ny, self.nx), dtype=bool)
        self.visit_counts = np.zeros((self.ny, self.nx), dtype=np.int32)
        self.coverage_history: List[Tuple[float, float]] = []

        # Target sweep zone mask (e.g. centered 2.6 x 2.6 m box inside [0, 300] cm walls)
        sweep_margin = max(0.0, float(config.hard_wall_margin_cm))
        self.sweep_zone_mask = (
            (self.grid_x >= sweep_margin)
            & (self.grid_x <= config.workspace_width_cm - sweep_margin)
            & (self.grid_y >= sweep_margin)
            & (self.grid_y <= config.workspace_height_cm - sweep_margin)
        )

        # Reachable cell mask given virtual boundary margin
        margin = config.center_boundary_margin_cm - (config.robot_width_cm / 2.0)
        self.reachable_mask = (
            (self.grid_x >= margin)
            & (self.grid_x <= config.workspace_width_cm - margin)
            & (self.grid_y >= margin)
            & (self.grid_y <= config.workspace_height_cm - margin)
        )
        self.last_pose: Optional[Tuple[float, float, float]] = None

    def mark_pose(self, x_cam_cm: float, y_cam_cm: float, theta_rad: float, timestamp_s: Optional[float] = None):
        """Mark all grid cells covered by the robot footprint at camera pose (x, y, theta)."""
        dx = self.grid_x - x_cam_cm
        dy = self.grid_y - y_cam_cm
        c = math.cos(theta_rad)
        s = math.sin(theta_rad)
        # Project cell centers into robot body frame (camera at front-edge middle (0, 0))
        x_local = dx * c + dy * s
        y_local = -dx * s + dy * c

        half_w = self.config.robot_width_cm / 2.0
        length = self.config.robot_length_cm
        inside = (x_local >= -length) & (x_local <= 0.0) & (np.abs(y_local) <= half_w)

        newly_covered = inside & (~self.covered)
        self.covered |= inside
        self.visit_counts[newly_covered] += 1
        self.last_pose = (float(x_cam_cm), float(y_cam_cm), float(theta_rad))

        if timestamp_s is not None:
            self.coverage_history.append((float(timestamp_s), self.coverage_percentage))

    def mark_motion(
        self,
        x_cam_cm: float,
        y_cam_cm: float,
        theta_rad: float,
        timestamp_s: Optional[float] = None,
    ):
        """Mark cells swept smoothly from last_pose to current pose, then mark current pose."""
        if self.last_pose is not None:
            px, py, ptheta = self.last_pose
            dist = math.hypot(x_cam_cm - px, y_cam_cm - py)
            if dist > self.cell_size_cm * 0.5:
                steps = max(2, int(math.ceil(dist / (self.cell_size_cm * 0.5))))
                for i in range(1, steps):
                    alpha = i / steps
                    ix = px + alpha * (x_cam_cm - px)
                    iy = py + alpha * (y_cam_cm - py)
                    dtheta = math.atan2(math.sin(theta_rad - ptheta), math.cos(theta_rad - ptheta))
                    itheta = ptheta + alpha * dtheta
                    self.mark_pose(ix, iy, itheta, timestamp_s=None)
        self.mark_pose(x_cam_cm, y_cam_cm, theta_rad, timestamp_s=timestamp_s)

    @property
    def total_cells(self) -> int:
        return int(self.covered.size)

    @property
    def covered_cells(self) -> int:
        return int(np.count_nonzero(self.covered))

    @property
    def coverage_percentage(self) -> float:
        return 100.0 * self.covered_cells / max(1, self.total_cells)

    @property
    def reachable_cells(self) -> int:
        return int(np.count_nonzero(self.reachable_mask))

    @property
    def covered_reachable_cells(self) -> int:
        return int(np.count_nonzero(self.covered & self.reachable_mask))

    @property
    def reachable_coverage_percentage(self) -> float:
        return 100.0 * self.covered_reachable_cells / max(1, self.reachable_cells)

    @property
    def sweep_zone_cells(self) -> int:
        return int(np.count_nonzero(self.sweep_zone_mask))

    @property
    def covered_sweep_zone_cells(self) -> int:
        return int(np.count_nonzero(self.covered & self.sweep_zone_mask))

    @property
    def sweep_zone_coverage_percentage(self) -> float:
        return 100.0 * self.covered_sweep_zone_cells / max(1, self.sweep_zone_cells)

    def uncovered_interior_cells(self) -> int:
        return int(np.count_nonzero((~self.covered) & self.reachable_mask))

    def is_point_covered(self, x_cm: float, y_cm: float) -> bool:
        xi = int(np.clip(math.floor(x_cm / self.cell_size_cm), 0, self.nx - 1))
        yi = int(np.clip(math.floor(y_cm / self.cell_size_cm), 0, self.ny - 1))
        return bool(self.covered[yi, xi])

    def next_missed_spot_center(
        self,
        robot_center_x_cm: float,
        robot_center_y_cm: float,
        safe_bounds_cm: Tuple[float, float, float, float],
        visited_targets: List[Tuple[float, float]],
        min_sep_cm: float = 10.0,
    ) -> Optional[Tuple[float, float]]:
        """Select the nearest uncovered reachable region clamped within safe center bounds."""
        uncov_ys, uncov_xs = np.nonzero((~self.covered) & self.reachable_mask)
        if len(uncov_xs) == 0:
            return None

        sx_min, sx_max, sy_min, sy_max = safe_bounds_cm
        best_score = float("inf")
        best_target: Optional[Tuple[float, float]] = None

        for yi, xi in zip(uncov_ys, uncov_xs):
            ux = float(self.x_centers[xi])
            uy = float(self.y_centers[yi])
            tx = float(np.clip(ux, sx_min, sx_max))
            ty = float(np.clip(uy, sy_min, sy_max))

            if any(math.hypot(tx - vx, ty - vy) < min_sep_cm for vx, vy in visited_targets):
                continue

            # Count uncovered reachable neighbors in 3x3 window to prioritize real strips over isolated 1-cell noise
            y0, y1 = max(0, yi - 1), min(self.ny, yi + 2)
            x0, x1 = max(0, xi - 1), min(self.nx, xi + 2)
            patch_uncov = int(np.count_nonzero((~self.covered[y0:y1, x0:x1]) & self.reachable_mask[y0:y1, x0:x1]))
            if patch_uncov < 2 and len(uncov_xs) > 5:
                continue

            dist = math.hypot(tx - robot_center_x_cm, ty - robot_center_y_cm)
            # Slight bonus for larger uncovered patches while remaining strongly nearest-first
            score = dist - 3.0 * patch_uncov
            if score < best_score:
                best_score = score
                best_target = (tx, ty)

        return best_target

    def save_npz(self, path: str, waypoints: Optional[List[SpiralWaypoint]] = None):
        payload = {
            'covered': self.covered.astype(np.uint8),
            'reachable_mask': self.reachable_mask.astype(np.uint8),
            'sweep_zone_mask': self.sweep_zone_mask.astype(np.uint8),
            'x_centers': self.x_centers,
            'y_centers': self.y_centers,
            'cell_size_cm': np.array([self.cell_size_cm]),
            'workspace_cm': np.array([self.config.workspace_width_cm, self.config.workspace_height_cm]),
            'coverage_history': np.array(self.coverage_history, dtype=float)
            if self.coverage_history else np.zeros((0, 2), dtype=float),
        }
        if waypoints:
            payload['planned_waypoints'] = np.array(
                [[w.x_cm, w.y_cm, w.center_x_cm, w.center_y_cm, w.heading_rad] for w in waypoints],
                dtype=float,
            )
        np.savez(path, **payload)


class CoverageGuaranteeAnalyzer:
    """Analytical & empirical coverage performance guarantee summary (HW5 Extra Credit)."""

    @staticmethod
    def analyze(
        config: CoverageConfig,
        waypoints: List[SpiralWaypoint],
        tracker: Optional[CoverageTracker] = None,
        max_localization_error_cm: Optional[float] = None,
    ) -> Dict[str, object]:
        W = config.workspace_width_cm
        H = config.workspace_height_cm
        w_eff = config.effective_width_cm
        s = config.resolved_spacing_cm
        overlap = max(0.0, w_eff - s)
        center_margin = config.center_boundary_margin_cm
        outer_unreached_strip = max(0.0, center_margin - (config.robot_width_cm / 2.0))

        reach_w = max(0.0, W - 2.0 * outer_unreached_strip)
        reach_h = max(0.0, H - 2.0 * outer_unreached_strip)
        theoretical_reachable_pct = 100.0 * (reach_w * reach_h) / max(1e-6, W * H)

        # Maximum cross-track tracking/localization error tolerated without leaving an interior gap:
        # Adjacent strips overlap as long as s + 2 * e_perp <= w_eff => e_perp <= overlap / 2.
        gap_free_error_bound_cm = overlap / 2.0

        planned_len_cm = 0.0
        for i in range(len(waypoints) - 1):
            planned_len_cm += math.hypot(
                waypoints[i + 1].center_x_cm - waypoints[i].center_x_cm,
                waypoints[i + 1].center_y_cm - waypoints[i].center_y_cm,
            )

        result: Dict[str, object] = {
            'config': asdict(config),
            'spiral_spacing_cm': s,
            'pass_overlap_cm': overlap,
            'center_boundary_margin_cm': center_margin,
            'outer_boundary_strip_cm': outer_unreached_strip,
            'theoretical_max_reachable_coverage_pct': round(theoretical_reachable_pct, 2),
            'gap_free_cross_track_error_bound_cm': round(gap_free_error_bound_cm, 2),
            'planned_waypoints_count': len(waypoints),
            'planned_path_length_cm': round(planned_len_cm, 1),
            'assumptions': [
                f"Workspace is rectangular ({W:.1f} x {H:.1f} cm) with no unmapped interior obstacles.",
                f"Robot footprint is {config.robot_width_cm:.1f} x {config.robot_length_cm:.1f} cm with camera {config.camera_offset_from_center_cm:.1f} cm ahead of center.",
                f"Virtual boundary margin ({center_margin:.2f} cm for center) prevents wall collisions during 90/360 deg turns, leaving an outer {outer_unreached_strip:.2f} cm perimeter strip unvisited.",
                f"Interior pass-to-pass spacing s={s:.1f} cm < effective width {w_eff:.1f} cm guarantees 100% interior coverage whenever cross-track pose/tracking error <= {gap_free_error_bound_cm:.2f} cm.",
            ],
        }
        if max_localization_error_cm is not None:
            result['observed_max_localization_sigma_cm'] = round(max_localization_error_cm, 2)
            result['zero_gap_condition_satisfied'] = bool(max_localization_error_cm <= gap_free_error_bound_cm)
        if tracker is not None:
            result['empirical_total_coverage_pct'] = round(tracker.coverage_percentage, 2)
            result['empirical_reachable_coverage_pct'] = round(tracker.reachable_coverage_percentage, 2)
            result['empirical_sweep_zone_coverage_pct'] = round(tracker.sweep_zone_coverage_percentage, 2)
            result['uncovered_reachable_cells'] = tracker.uncovered_interior_cells()
        return result
