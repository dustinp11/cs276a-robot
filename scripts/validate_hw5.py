#!/usr/bin/env python3
"""Focused end-to-end simulation & integration validation for HW5 (no ROS hardware required)."""

import json
import math
from pathlib import Path
import py_compile
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from robot_testing.hw3_ekf_slam import (
    CameraExtrinsics,
    invert_transform,
    make_transform,
    euler_to_rotation_matrix,
    wrap_angle,
)
from robot_testing.hw5_control import HW5BehaviorCoordinator, HW5State, MotionConfig
from robot_testing.hw5_coverup import format_coverup_seed_summary, load_prior_run_state
from robot_testing.hw5_coverage import (
    CoverageConfig,
    CoverageGuaranteeAnalyzer,
    CoverageTracker,
    SquareSpiralPlanner,
)
from robot_testing.hw5_slam import DetectionInput, HW5SlamEngine
from robot_testing.hw5_visualization import render_hw5_report_plots


def check_syntax():
    root = Path(__file__).resolve().parent.parent
    py_files = list((root / "robot_testing").glob("*.py")) + list((root / "launch").glob("*.py"))
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
    print(f"[PASS] Syntax check passed for {len(py_files)} Python & launch files.")


def simulate_apriltag_observations(
    true_pose: tuple,
    true_landmarks: list,
    extrinsics: CameraExtrinsics,
    rng: np.random.Generator,
    fov_half_deg: float = 42.0,
    max_range_m: float = 4.5,
    blind: bool = False,
):
    """Synthesize camera->tag TF observations for tags currently inside camera FOV."""
    if blind:
        return []
    rx, ry, rtheta = true_pose
    r_wb = euler_to_rotation_matrix(0.0, 0.0, rtheta)
    t_world_base = make_transform(r_wb, [rx, ry, 0.0])
    t_world_cam = t_world_base @ extrinsics.t_base_cam
    t_cam_world = invert_transform(t_world_cam)

    dets = []
    for lm in true_landmarks:
        lx, ly, lz = lm["x_m"], lm["y_m"], lm.get("z_m", 0.15)
        facing = math.radians(lm["facing_deg"])
        s, c = math.sin(facing), math.cos(facing)
        axes = np.array([[-s, 0.0, c], [c, 0.0, s], [0.0, 1.0, 0.0]], dtype=float)
        t_world_tag = make_transform(axes, [lx, ly, lz])
        t_cam_tag = t_cam_world @ t_world_tag

        z_cam = float(t_cam_tag[2, 3])
        x_cam = float(t_cam_tag[0, 3])
        dist = float(np.linalg.norm(t_cam_tag[:3, 3]))
        if z_cam <= 0.15 or dist > max_range_m:
            continue

        horiz_angle_deg = math.degrees(math.atan2(abs(x_cam), z_cam))
        if horiz_angle_deg > fov_half_deg:
            continue

        # Check tag faces toward the camera (normal dot view vector < 0)
        tag_normal_world = np.array([math.cos(facing), math.sin(facing)])
        to_cam = np.array([rx - lx, ry - ly])
        if np.dot(tag_normal_world, to_cam) <= 0.05:
            continue

        # Add realistic PnP range/lateral measurement noise
        noisy_t = t_cam_tag.copy()
        noisy_t[0, 3] += float(rng.normal(0.0, 0.012))
        noisy_t[2, 3] += float(rng.normal(0.0, 0.015))
        dets.append(DetectionInput(
            family=lm["family"],
            tag_id=int(lm["id"]),
            hamming=0,
            decision_margin=55.0,
            t_cam_tag=noisy_t,
        ))
    return dets


def run_closed_loop_sim(surveyed_mode: bool, out_dir: Path, use_known_start_pose: bool = True):
    rng = np.random.default_rng(42)
    root = Path(__file__).resolve().parent.parent
    cfg_path = root / "config/hw5_landmarks.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    true_landmarks = cfg_data["landmarks"]

    # Explicitly configure surveyed flag on temp copy so both modes are tested
    cfg_copy = dict(cfg_data)
    cfg_copy["surveyed"] = bool(surveyed_mode)
    sim_cfg_path = out_dir / "sim_landmarks.json"
    sim_cfg_path.write_text(json.dumps(cfg_copy), encoding="utf-8")

    slam = HW5SlamEngine(
        landmarks_config_path=str(sim_cfg_path),
        start_pose_cm=(150.0, 150.0, math.pi / 2.0),
        motion_prediction_source="cmd_vel",
        use_known_start_pose=use_known_start_pose,
    )
    cov_cfg = CoverageConfig()
    mot_cfg = MotionConfig(max_pose_age_s=3.5)
    coord = HW5BehaviorCoordinator(cov_cfg, mot_cfg, start_cm=(150.0, 150.0), start_yaw_rad=math.pi / 2.0)

    # True robot starts at configured (150, 150, 90 deg), or off-center when testing unknown-start PnP init
    true_pose = (
        [1.55, 1.45, math.radians(35.0)]
        if (surveyed_mode and not use_known_start_pose)
        else [1.50, 1.50, math.radians(90.0)]
    )
    sim_time = 100.0
    traj_rows = []
    injected_blackout = False
    blackout_until = 0.0
    saw_spin = False
    saw_recovery = False
    saw_cleanup = False
    min_wall_clearance_cm = float("inf")

    def observe(blind=False):
        dets = simulate_apriltag_observations(tuple(true_pose), true_landmarks, slam.extrinsics, rng, blind=blind)
        res = slam.process_detections(dets, stamp_s=sim_time, monotonic_now_s=sim_time)
        sp, st = slam.pose_uncertainty()
        coord.update_slam_state(
            x_m=res.pose.x,
            y_m=res.pose.y,
            yaw_rad=res.pose.theta,
            sigma_pos_m=sp,
            sigma_theta_rad=st,
            pose_initialized=res.pose_initialized,
            surveyed=slam.surveyed,
            observed_landmarks=slam.observed_landmarks_count,
            total_visual_updates=slam.total_visual_updates,
            now_s=sim_time,
        )

    def pivot_true_pose(dtheta_rad: float):
        """Pivot simulated differential-drive robot around geometric/wheel-axle center (9.5 cm behind camera)."""
        cx = true_pose[0] - 0.095 * math.cos(true_pose[2])
        cy = true_pose[1] - 0.095 * math.sin(true_pose[2])
        new_theta = wrap_angle(true_pose[2] + dtheta_rad)
        true_pose[0] = cx + 0.095 * math.cos(new_theta)
        true_pose[1] = cy + 0.095 * math.sin(new_theta)
        true_pose[2] = new_theta

    observe()
    if use_known_start_pose:
        init_p = slam.robot_pose
        assert abs(init_p.x - 1.50) < 0.05 and abs(init_p.y - 1.50) < 0.05, (
            f"Expected initial SLAM position near (150, 150) cm, got ({init_p.x*100:.1f}, {init_p.y*100:.1f})"
        )
        assert abs(wrap_angle(init_p.theta - math.pi / 2.0)) < math.radians(5.0), (
            f"Expected initial SLAM yaw near 90 deg, got {math.degrees(init_p.theta):.1f} deg"
        )
    for step_idx in range(1500):
        directive = coord.step(sim_time)
        if coord.state == HW5State.INITIAL_ROTATION_360:
            saw_spin = True
        if coord.state == HW5State.LOCALIZATION_RECOVERY:
            saw_recovery = True
        if coord.state in (HW5State.CLEANUP_ORIENT, HW5State.CLEANUP_DRIVE):
            saw_cleanup = True
        corners = coord.boundary_monitor.footprint_corners(
            true_pose[0] * 100.0, true_pose[1] * 100.0, true_pose[2]
        )
        for cx_cm, cy_cm in corners:
            min_wall_clearance_cm = min(
                min_wall_clearance_cm,
                cx_cm,
                cov_cfg.workspace_width_cm - cx_cm,
                cy_cm,
                cov_cfg.workspace_height_cm - cy_cm,
            )

        # Inject a 4.5s localization blackout (> max_pose_age_s=3.5s) mid-coverage to test stop + recovery
        if (
            not injected_blackout
            and coord.state == HW5State.COVERAGE_DRIVE
            and coord.current_wp_idx >= 10
        ):
            injected_blackout = True
            blackout_until = sim_time + 4.5

        if directive.action in ("DONE", "STOP"):
            break
        elif directive.action == "WAIT":
            sim_time += 0.2
            observe(blind=(sim_time < blackout_until))
        elif directive.action == "RECOVER":
            # Turn 30 deg in place during recovery; clear blackout after 1st turn
            turn_rad = math.radians(mot_cfg.search_step_deg)
            dur = turn_rad / mot_cfg.turn_rate_radps
            slam.predict_cmd_vel(0.0, mot_cfg.turn_rate_radps, dur)
            pivot_true_pose(turn_rad * 0.98)
            sim_time += dur + mot_cfg.settle_time_s
            blackout_until = 0.0
            observe(blind=False)
        elif directive.action == "TURN":
            ang = directive.value
            dur = abs(ang) / mot_cfg.turn_rate_radps
            omega = math.copysign(mot_cfg.turn_rate_radps, ang)
            slam.predict_cmd_vel(0.0, omega, dur)
            # Small physical turn noise
            pivot_true_pose(ang * (1.0 + float(rng.normal(0.0, 0.015))))
            sim_time += dur + mot_cfg.settle_time_s
            observe(blind=(sim_time < blackout_until))
        elif directive.action == "DRIVE":
            dist = directive.value
            dur = dist / mot_cfg.speed_mps
            slam.predict_cmd_vel(mot_cfg.speed_mps, 0.0, dur)
            actual_d = dist * (1.0 + float(rng.normal(0.0, 0.015)))
            true_pose[0] += actual_d * math.cos(true_pose[2])
            true_pose[1] += actual_d * math.sin(true_pose[2])
            sim_time += dur + mot_cfg.settle_time_s
            observe(blind=(sim_time < blackout_until))

        # Verify virtual boundary never violated by true footprint
        assert coord.boundary_monitor.is_within_workspace(
            true_pose[0] * 100.0, true_pose[1] * 100.0, true_pose[2], margin_cm=-1.0
        ), f"Robot exited workspace at {true_pose}"

        sp, st = slam.pose_uncertainty()
        tx_m, ty_m = coord.current_target_xy_m()
        traj_rows.append((
            sim_time,
            coord.current_x_m * 100.0,
            coord.current_y_m * 100.0,
            coord.current_yaw_rad,
            math.degrees(coord.current_yaw_rad),
            sp * 100.0,
            math.degrees(st),
            coord.state.value,
            coord.current_wp_idx,
            tx_m * 100.0,
            ty_m * 100.0,
            math.hypot(tx_m - coord.current_x_m, ty_m - coord.current_y_m) * 100.0,
            0.0,
            coord.tracker.coverage_percentage,
            coord.tracker.reachable_coverage_percentage,
            int(coord.is_pose_fresh(sim_time)),
            coord.observed_landmarks,
        ))

    assert saw_spin, "Did not execute initial 360-degree rotation!"
    assert saw_recovery, "Did not trigger localization recovery on blackout!"
    assert coord.state == HW5State.COMPLETED, f"Expected COMPLETED, got {coord.state} ({coord.stop_reason})"
    assert coord.tracker.reachable_coverage_percentage >= cov_cfg.completion_threshold_pct or (
        saw_cleanup and coord.tracker.reachable_coverage_percentage >= 94.0
    ), f"Expected >= {cov_cfg.completion_threshold_pct}% reachable coverage or completed cleanup"
    min_req_clear = 15.0 if surveyed_mode else 14.0
    assert min_wall_clearance_cm >= min_req_clear, f"Wall clearance dropped too low: {min_wall_clearance_cm:.2f} cm"
    expected_keys = {("36h11", int(lm["id"])) for lm in true_landmarks}
    assert expected_keys.issubset(slam.ekf.landmarks.keys()), (
        f"Missing landmarks in EKF map: {expected_keys - set(slam.ekf.landmarks.keys())}"
    )
    assert ("36h11", 1) in [k for k in expected_keys]
    assert len(coord.waypoints) >= 20
    sx_min, _, _, sy_max = coord.planner.safe_center_bounds_cm()
    assert abs(coord.waypoints[1].center_x_cm - 150.0) < 1e-3 and abs(coord.waypoints[1].center_y_cm - sy_max) < 1e-3, (
        f"Expected WP 1 at top-edge center (150.00, {sy_max:.2f}), got ({coord.waypoints[1].center_x_cm:.2f}, {coord.waypoints[1].center_y_cm:.2f})"
    )
    assert abs(coord.waypoints[2].center_x_cm - sx_min) < 1e-3 and abs(coord.waypoints[2].center_y_cm - sy_max) < 1e-3, (
        f"Expected WP 2 at top-left ({sx_min:.2f}, {sy_max:.2f}), got ({coord.waypoints[2].center_x_cm:.2f}, {coord.waypoints[2].center_y_cm:.2f})"
    )
    assert coord.tracker.sweep_zone_coverage_percentage >= 85.0, (
        f"Low sweep zone coverage: {coord.tracker.sweep_zone_coverage_percentage}"
    )
    assert coord.tracker.coverage_percentage >= 64.0, f"Low coverage: {coord.tracker.coverage_percentage}"
    assert coord.tracker.reachable_coverage_percentage >= 94.0, f"Low reachable coverage: {coord.tracker.reachable_coverage_percentage}"

    # Write outputs & render plots
    with open(out_dir / "hw5_trajectory.csv", "w", encoding="utf-8") as f:
        f.write(
            "timestamp_s,x_cm,y_cm,yaw_rad,yaw_deg,sigma_pos_cm,sigma_theta_deg,"
            "state,waypoint_idx,target_x_cm,target_y_cm,pos_err_cm,heading_err_deg,"
            "coverage_pct,reachable_coverage_pct,visual_fresh,landmarks\n"
        )
        for r in traj_rows:
            f.write(
                f"{r[0]:.2f},{r[1]:.2f},{r[2]:.2f},{r[3]:.4f},{r[4]:.2f},"
                f"{r[5]:.2f},{r[6]:.2f},{r[7]},{r[8]},{r[9]:.2f},{r[10]:.2f},"
                f"{r[11]:.2f},{r[12]:.2f},{r[13]:.2f},{r[14]:.2f},{r[15]},{r[16]}\n"
            )
    snap = slam.get_landmarks_snapshot()
    with open(out_dir / "hw5_landmarks_slam.csv", "w", encoding="utf-8") as f:
        f.write("family,tag_id,x_cm,y_cm,sigma_x_cm,sigma_y_cm,cov_xy,observations\n")
        for _, lm in sorted(snap.items()):
            f.write(
                f"{lm['family']},{lm['tag_id']},{lm['x_m']*100:.2f},{lm['y_m']*100:.2f},"
                f"{lm['sigma_x_m']*100:.2f},{lm['sigma_y_m']*100:.2f},{lm['cov_xy']:.6f},{lm['observations']}\n"
            )
    coord.tracker.save_npz(str(out_dir / "hw5_coverage_grid.npz"), coord.waypoints)
    guarantee = CoverageGuaranteeAnalyzer.analyze(cov_cfg, coord.waypoints, coord.tracker)
    (out_dir / "hw5_summary.json").write_text(json.dumps({
        "final_state": coord.state.value,
        "coverage_pct": round(coord.tracker.coverage_percentage, 2),
        "reachable_coverage_pct": round(coord.tracker.reachable_coverage_percentage, 2),
        "sweep_zone_coverage_pct": round(coord.tracker.sweep_zone_coverage_percentage, 2),
        "spiral_end_coverage_pct": coord.spiral_end_coverage_pct,
        "spiral_end_reachable_pct": coord.spiral_end_reachable_pct,
        "cleanup_targets_visited": coord.cleanup_targets_visited,
        "observed_landmarks": coord.observed_landmarks,
        "recovery_attempts": coord.recovery_attempts,
        "guarantee_analysis": guarantee,
    }, indent=2), encoding="utf-8")

    map_png, time_png = render_hw5_report_plots(str(out_dir), str(sim_cfg_path), interactive=False)
    assert map_png.exists() and map_png.stat().st_size > 10000
    assert time_png.exists() and time_png.stat().st_size > 5000

    print(
        f"[PASS] Closed-loop sim (surveyed={surveyed_mode}): state={coord.state.value}, "
        f"sweep_zone={coord.tracker.sweep_zone_coverage_percentage:.1f}%, "
        f"spiral_end={coord.spiral_end_coverage_pct}% (reach={coord.spiral_end_reachable_pct}%), "
        f"final_cov={coord.tracker.coverage_percentage:.1f}% (reachable={coord.tracker.reachable_coverage_percentage:.1f}%), "
        f"cleanup_targets={coord.cleanup_targets_visited}, min_wall_clear={min_wall_clearance_cm:.2f}cm, "
        f"landmarks={coord.observed_landmarks}/12, recovery_triggered={saw_recovery}, plots={map_png.name}"
    )


def check_cleanup_revisit():
    """Verify post-spiral missed-spot cleanup enters CLEANUP states and covers missed patches."""
    cov_cfg = CoverageConfig(cleanup_enabled=True, cleanup_target_reachable_pct=97.0, max_cleanup_targets=5)
    mot_cfg = MotionConfig(max_pose_age_s=5.5)
    coord = HW5BehaviorCoordinator(cov_cfg, mot_cfg, start_cm=(150.0, 150.0))

    # Populate spiral waypoints and pre-mark all reachable cells covered except a 25x25 cm missed patch
    pose = [1.595, 1.50, 0.0]
    t = 10.0
    coord.update_slam_state(
        x_m=pose[0],
        y_m=pose[1],
        yaw_rad=pose[2],
        sigma_pos_m=0.02,
        sigma_theta_rad=0.02,
        pose_initialized=True,
        surveyed=True,
        observed_landmarks=6,
        total_visual_updates=10,
        now_s=t,
    )
    coord.state = HW5State.PLAN_SPIRAL
    coord._step_plan_spiral(t)

    missed_patch = (
        (coord.tracker.grid_x >= 60.0)
        & (coord.tracker.grid_x <= 125.0)
        & (coord.tracker.grid_y >= 60.0)
        & (coord.tracker.grid_y <= 125.0)
    )
    coord.tracker.covered = coord.tracker.reachable_mask & (~missed_patch)
    initial_reach = coord.tracker.reachable_coverage_percentage
    assert initial_reach < 95.0, f"Expected missed patch to drop reachable coverage, got {initial_reach}"

    # Simulate finishing the last spiral waypoint and stepping through cleanup
    coord.current_wp_idx = len(coord.waypoints)
    saw_cleanup_orient = False
    saw_cleanup_drive = False
    min_wall_clear = float("inf")
    vis_updates = 10

    for _ in range(200):
        directive = coord.step(t)
        if coord.state == HW5State.CLEANUP_ORIENT:
            saw_cleanup_orient = True
        if coord.state == HW5State.CLEANUP_DRIVE:
            saw_cleanup_drive = True
        corners = coord.boundary_monitor.footprint_corners(pose[0] * 100.0, pose[1] * 100.0, pose[2])
        for cx_cm, cy_cm in corners:
            min_wall_clear = min(
                min_wall_clear,
                cx_cm,
                cov_cfg.workspace_width_cm - cx_cm,
                cy_cm,
                cov_cfg.workspace_height_cm - cy_cm,
            )

        if directive.action in ("DONE", "STOP"):
            break
        elif directive.action == "WAIT":
            t += 0.2
        elif directive.action == "TURN":
            cx = pose[0] - 0.095 * math.cos(pose[2])
            cy = pose[1] - 0.095 * math.sin(pose[2])
            pose[2] = wrap_angle(pose[2] + directive.value)
            pose[0] = cx + 0.095 * math.cos(pose[2])
            pose[1] = cy + 0.095 * math.sin(pose[2])
            t += 1.0
        elif directive.action == "DRIVE":
            pose[0] += directive.value * math.cos(pose[2])
            pose[1] += directive.value * math.sin(pose[2])
            t += 1.2
        vis_updates += 1
        coord.update_slam_state(
            x_m=pose[0],
            y_m=pose[1],
            yaw_rad=pose[2],
            sigma_pos_m=0.02,
            sigma_theta_rad=0.02,
            pose_initialized=True,
            surveyed=True,
            observed_landmarks=6,
            total_visual_updates=vis_updates,
            now_s=t,
        )

    assert saw_cleanup_orient and saw_cleanup_drive, "Cleanup orient/drive states were not exercised!"
    assert coord.state == HW5State.COMPLETED, f"Expected COMPLETED, got {coord.state} ({coord.stop_reason})"
    assert coord.cleanup_targets_visited >= 1, "Expected at least 1 cleanup target visited"
    assert coord.tracker.reachable_coverage_percentage > initial_reach + 1.0, "Cleanup did not increase coverage!"
    assert min_wall_clear >= 5.0, f"Cleanup violated 5cm wall margin: {min_wall_clear:.2f}cm"
    print(
        f"[PASS] Cleanup revisit: {initial_reach:.1f}% -> {coord.tracker.reachable_coverage_percentage:.1f}% reachable "
        f"(targets={coord.cleanup_targets_visited}, min_wall_clear={min_wall_clear:.2f}cm)"
    )


def check_coverup_resume():
    """Verify cover-up mode resumes in-place from hw5_results/ without re-running the spiral."""
    root = Path(__file__).resolve().parent.parent
    prior_dir = root / "hw5_results"
    if not (prior_dir / "hw5_coverage_grid.npz").is_file():
        print("[SKIP] hw5_results/ not present; skipping cover-up resume check.")
        return

    prior = load_prior_run_state(str(prior_dir))
    slam = HW5SlamEngine(
        landmarks_config_path=str(root / "config" / "hw5_landmarks.json"),
        start_pose_cm=(prior["start_x_cm"], prior["start_y_cm"], prior["start_yaw_rad"]),
        use_known_start_pose=True,
        override_start_pose=True,
    )
    init_x_cm = float(slam.ekf.mu[0]) * 100.0
    init_y_cm = float(slam.ekf.mu[1]) * 100.0
    init_yaw_deg = math.degrees(float(slam.ekf.mu[2]))
    assert abs(init_x_cm - prior["start_x_cm"]) < 1e-4, f"SLAM x override mismatch: {init_x_cm} vs {prior['start_x_cm']}"
    assert abs(init_y_cm - prior["start_y_cm"]) < 1e-4, f"SLAM y override mismatch: {init_y_cm} vs {prior['start_y_cm']}"
    assert abs(wrap_angle(float(slam.ekf.mu[2]) - prior["start_yaw_rad"])) < 1e-4, "SLAM yaw override mismatch"

    cov_cfg = CoverageConfig(
        stop_on_coverage_threshold=False,
        cleanup_enabled=True,
        cleanup_target_reachable_pct=99.5,
        max_cleanup_targets=40,
    )
    mot_cfg = MotionConfig(
        min_landmarks_for_init=1,
        min_visual_updates_for_init=1,
    )
    coord = HW5BehaviorCoordinator(
        cov_cfg,
        mot_cfg,
        start_cm=(prior["start_x_cm"], prior["start_y_cm"]),
        start_yaw_rad=prior["start_yaw_rad"],
    )
    coord.seed_coverup_state(
        prior["covered"],
        prior["start_x_cm"],
        prior["start_y_cm"],
        prior["start_yaw_rad"],
    )
    seed_summary = format_coverup_seed_summary(coord, prior, "hw5_coverup_results")
    assert "uncovered_reachable=" in seed_summary, seed_summary
    initial_reach = coord.tracker.reachable_coverage_percentage

    pose = [prior["start_x_cm"] / 100.0, prior["start_y_cm"] / 100.0, prior["start_yaw_rad"]]
    t = 0.0
    vis = 1
    coord.update_slam_state(pose[0], pose[1], pose[2], 0.02, 0.02, True, True, 12, vis, t)

    seen_states = set()
    min_wall_clear = math.inf
    for _ in range(400):
        directive = coord.step(t)
        seen_states.add(coord.state)
        clr = coord.boundary_monitor.min_wall_clearance_cm(pose[0] * 100.0, pose[1] * 100.0, pose[2])
        min_wall_clear = min(min_wall_clear, clr)
        if directive.action == "DONE":
            break
        if directive.action == "TURN":
            cx = pose[0] - 0.095 * math.cos(pose[2])
            cy = pose[1] - 0.095 * math.sin(pose[2])
            pose[2] = wrap_angle(pose[2] + directive.value)
            pose[0] = cx + 0.095 * math.cos(pose[2])
            pose[1] = cy + 0.095 * math.sin(pose[2])
            t += 1.0
        elif directive.action == "DRIVE":
            pose[0] += directive.value * math.cos(pose[2])
            pose[1] += directive.value * math.sin(pose[2])
            t += 1.2
        else:
            t += 0.2
        vis += 1
        coord.update_slam_state(pose[0], pose[1], pose[2], 0.02, 0.02, True, True, 12, vis, t)

    assert HW5State.CONFIRM_CENTER not in seen_states, "Cover-up should not move to center!"
    assert HW5State.INITIAL_ROTATION_360 not in seen_states, "Cover-up should not run initial 360 rotation!"
    assert HW5State.PLAN_SPIRAL not in seen_states, "Cover-up should not re-run spiral!"
    assert coord.state == HW5State.COMPLETED, f"Expected COMPLETED, got {coord.state} ({coord.stop_reason})"
    assert coord.cleanup_targets_visited >= 1, "Cover-up did not visit any cleanup targets"
    assert coord.tracker.reachable_coverage_percentage >= 98.5, (
        f"Cover-up reachable coverage too low: {coord.tracker.reachable_coverage_percentage:.1f}%"
    )
    assert min_wall_clear >= 15.0, f"Cover-up approached wall too closely: {min_wall_clear:.2f}cm"
    print(
        f"[PASS] Cover-up resume from ({init_x_cm:.1f}, {init_y_cm:.1f} cm, {init_yaw_deg:.1f} deg): "
        f"{initial_reach:.1f}% -> {coord.tracker.reachable_coverage_percentage:.1f}% reachable "
        f"(targets={coord.cleanup_targets_visited}, min_wall_clear={min_wall_clear:.2f}cm)"
    )


def check_rotate_until_tag_recovery():
    """Verify losing AprilTags at startup or after a drive immediately enters LOCALIZATION_RECOVERY."""
    cov_cfg = CoverageConfig()
    mot_cfg = MotionConfig()
    assert abs(mot_cfg.turn_time_360_s - 4.8) < 1e-6
    assert abs(mot_cfg.max_pose_age_s - 3.5) < 1e-6

    coord = HW5BehaviorCoordinator(cov_cfg, mot_cfg, start_cm=(150.0, 150.0), start_yaw_rad=math.pi / 2.0)
    # 1. Startup with no initial AprilTag for >2.5s should trigger RECOVER
    d0 = coord.step(10.0)
    assert d0.action == "WAIT" and coord.state == HW5State.INITIALIZE
    d1 = coord.step(12.6)
    assert d1.action == "RECOVER" and coord.state == HW5State.LOCALIZATION_RECOVERY

    # Recover once tag observation arrives
    coord.update_slam_state(1.50, 1.50, math.pi / 2.0, 0.03, 0.03, True, True, 3, 1, 13.0)
    d2 = coord.step(13.1)
    assert d2.action == "WAIT" and coord.state == HW5State.INITIALIZE

    # 2. Driving without any new AprilTag update afterwards must trigger RECOVER instead of a 2nd blind drive
    coord.state = HW5State.PLAN_SPIRAL
    coord._step_plan_spiral(13.2)
    # Skip orient by stepping any TURN toward WP 1 until DRIVE is issued
    t_cur = 13.3
    vis = 2
    for _ in range(10):
        d_drive = coord.step(t_cur)
        if d_drive.action == "DRIVE":
            break
        if d_drive.action == "TURN":
            cx = coord.current_x_m - 0.095 * math.cos(coord.current_yaw_rad)
            cy = coord.current_y_m - 0.095 * math.sin(coord.current_yaw_rad)
            nyaw = wrap_angle(coord.current_yaw_rad + d_drive.value)
            vis += 1
            t_cur += 0.5
            coord.update_slam_state(
                cx + 0.095 * math.cos(nyaw), cy + 0.095 * math.sin(nyaw), nyaw,
                0.03, 0.03, True, True, 4, vis, t_cur,
            )
    assert d_drive.action == "DRIVE"
    # Even before 3.5s expires, next step must NOT drive blind without seeing a tag
    d_lost = coord.step(t_cur + 1.5)
    assert d_lost.action == "RECOVER" and coord.state == HW5State.LOCALIZATION_RECOVERY

    # 3. Recover near edge slightly outside y=20cm virtual buffer and confirm it still drives along perimeter WP
    safe_along_bottom = coord.boundary_monitor.safe_forward_distance_cm(
        43.87, 25.77, math.radians(1.14), 40.0, margin_cm=cov_cfg.hard_wall_margin_cm
    )
    assert safe_along_bottom >= 39.0, f"Expected full perimeter drive step inside soft buffer, got {safe_along_bottom}"
    # Also confirm WP 2 (top-left along top edge) executes DRIVE from top-center
    _, _, _, sy_max = coord.planner.safe_center_bounds_cm()
    coord.current_wp_idx = 2
    coord.update_slam_state(1.50 - 0.095, sy_max / 100.0, math.pi, 0.04, 0.03, True, True, 12, vis + 1, t_cur + 2.0)
    assert coord.step(t_cur + 2.1).action == "WAIT"  # leaves LOCALIZATION_RECOVERY
    d_wp2 = coord.step(t_cur + 2.2)
    assert d_wp2.action == "DRIVE" and coord.current_wp_idx == 2, (
        f"Expected DRIVE along top edge WP 2, got {d_wp2.action} at WP {coord.current_wp_idx}"
    )
    print("[PASS] Rotate-in-place tag recovery & HW4-safe motion parameters verified.")


def main():
    check_syntax()
    check_rotate_until_tag_recovery()
    check_cleanup_revisit()
    check_coverup_resume()
    with tempfile.TemporaryDirectory(prefix="hw5_val_") as tmp:
        tmp_path = Path(tmp)
        d1 = tmp_path / "unsurveyed"
        d1.mkdir()
        run_closed_loop_sim(surveyed_mode=False, out_dir=d1)

        d2 = tmp_path / "surveyed_known"
        d2.mkdir()
        run_closed_loop_sim(surveyed_mode=True, out_dir=d2, use_known_start_pose=True)

        d3 = tmp_path / "surveyed_pnp_init"
        d3.mkdir()
        run_closed_loop_sim(surveyed_mode=True, out_dir=d3, use_known_start_pose=False)
    print("[ALL HW5 VALIDATION CHECKS PASSED]")


if __name__ == "__main__":
    main()
