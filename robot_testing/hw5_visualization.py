"""HW5 Coverage & SLAM Trajectory Visualization.

Generates high-resolution plots for HW5 evaluation and homework report:
1. hw5_coverage_visualization.png:
   - Workspace boundaries & virtual boundary clearance margin
   - Covered vs uncovered 2D grid cells
   - Configured AprilTag landmarks (clearly flagged if placeholder)
   - SLAM-estimated landmark positions with uncertainty ellipses
   - Planned square-spiral trajectory
   - Actual SLAM-estimated robot trajectory
   - Current/final 16x19 cm robot footprint + camera reference point
   - Coverage percentage, landmark count, and behavior state summary
2. hw5_coverage_over_time.png:
   - Coverage percentage and pose uncertainty (sigma_pos) vs time
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
import numpy as np


def _configure_matplotlib(interactive: bool):
    if not interactive:
        matplotlib.use("Agg")


def _load_trajectory_csv(path: Path) -> dict:
    cols = {
        "timestamp_s": [],
        "x_cm": [],
        "y_cm": [],
        "yaw_rad": [],
        "yaw_deg": [],
        "sigma_pos_cm": [],
        "sigma_theta_deg": [],
        "state": [],
        "coverage_pct": [],
        "reachable_coverage_pct": [],
    }
    if not path.exists():
        return cols
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cols["timestamp_s"].append(float(row["timestamp_s"]))
            cols["x_cm"].append(float(row["x_cm"]))
            cols["y_cm"].append(float(row["y_cm"]))
            cols["yaw_rad"].append(float(row["yaw_rad"]))
            cols["yaw_deg"].append(float(row["yaw_deg"]))
            cols["sigma_pos_cm"].append(float(row["sigma_pos_cm"]))
            cols["sigma_theta_deg"].append(float(row["sigma_theta_deg"]))
            cols["state"].append(row["state"])
            cols["coverage_pct"].append(float(row["coverage_pct"]))
            cols["reachable_coverage_pct"].append(float(row.get("reachable_coverage_pct", row["coverage_pct"])))
    return cols


def _load_slam_landmarks_csv(path: Path) -> List[dict]:
    out = []
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append({
                "family": row["family"],
                "tag_id": int(row["tag_id"]),
                "x_cm": float(row["x_cm"]),
                "y_cm": float(row["y_cm"]),
                "sigma_x_cm": float(row["sigma_x_cm"]),
                "sigma_y_cm": float(row["sigma_y_cm"]),
                "observations": int(row["observations"]),
            })
    return out


def _footprint_corners(x_cm: float, y_cm: float, yaw_rad: float, w_cm: float = 16.0, l_cm: float = 19.0) -> List[Tuple[float, float]]:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    hw = w_cm / 2.0
    local = [(0.0, hw), (0.0, -hw), (-l_cm, -hw), (-l_cm, hw)]
    return [(x_cm + lx * c - ly * s, y_cm + lx * s + ly * c) for lx, ly in local]


def render_hw5_report_plots(
    output_dir: str = "hw5_results",
    landmarks_config_path: Optional[str] = None,
    interactive: bool = False,
    prior_dir: Optional[str] = None,
) -> Tuple[Path, Path]:
    _configure_matplotlib(interactive)
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    traj = _load_trajectory_csv(out_dir / "hw5_trajectory.csv")
    slam_lms = _load_slam_landmarks_csv(out_dir / "hw5_landmarks_slam.csv")

    grid_npz = out_dir / "hw5_coverage_grid.npz"
    summary_json = out_dir / "hw5_summary.json"
    summary = json.loads(summary_json.read_text(encoding="utf-8")) if summary_json.exists() else {}

    cfg_data = {}
    if landmarks_config_path and Path(landmarks_config_path).exists():
        cfg_data = json.loads(Path(landmarks_config_path).read_text(encoding="utf-8"))
    else:
        default_cfg = Path(__file__).resolve().parent.parent / "config/hw5_landmarks.json"
        if default_cfg.exists():
            cfg_data = json.loads(default_cfg.read_text(encoding="utf-8"))

    ws_w, ws_h = 300.0, 300.0
    covered = None
    reachable_mask = None
    x_centers = None
    y_centers = None
    cell_size_cm = 5.0
    planned_wps = None
    cov_hist = None

    if grid_npz.exists():
        data = np.load(grid_npz)
        covered = data["covered"].astype(bool)
        reachable_mask = data["reachable_mask"].astype(bool)
        x_centers = data["x_centers"]
        y_centers = data["y_centers"]
        cell_size_cm = float(data["cell_size_cm"][0])
        ws_w, ws_h = float(data["workspace_cm"][0]), float(data["workspace_cm"][1])
        if "planned_waypoints" in data:
            planned_wps = data["planned_waypoints"]
        if "coverage_history" in data:
            cov_hist = data["coverage_history"]
    elif traj["x_cm"]:
        # Reconstruct 2D coverage grid and planned spiral directly from CSV when NPZ wasn't saved
        from robot_testing.hw5_coverage import CoverageConfig, CoverageTracker, SquareSpiralPlanner
        cov_cfg = CoverageConfig()
        tracker = CoverageTracker(cov_cfg)
        for tx, ty, tyaw, tts in zip(traj["x_cm"], traj["y_cm"], traj["yaw_rad"], traj["timestamp_s"]):
            tracker.mark_motion(tx, ty, tyaw, tts)
        covered = tracker.covered
        reachable_mask = tracker.reachable_mask
        x_centers = tracker.x_centers
        y_centers = tracker.y_centers
        cell_size_cm = tracker.cell_size_cm
        ws_w, ws_h = cov_cfg.workspace_width_cm, cov_cfg.workspace_height_cm
        wps = SquareSpiralPlanner(cov_cfg).generate()
        planned_wps = np.array([[w.x_cm, w.y_cm, w.center_x_cm, w.center_y_cm, w.heading_rad] for w in wps], dtype=float)

    # -------------------------------------------------------------------------
    # Figure 1: Workspace Coverage Map + Trajectory + Landmarks + Footprint
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(13.5, 10.5), dpi=150)
    ax.set_aspect("equal")
    ax.set_xlim(-22, ws_w + 22)
    ax.set_ylim(-22, ws_h + 22)

    # Workspace boundary
    ax.add_patch(patches.Rectangle(
        (0.0, 0.0), ws_w, ws_h,
        linewidth=2.5, edgecolor="#0f172a", facecolor="#f8fafc", zorder=1,
        label=f"Workspace Boundary ({ws_w:.0f} x {ws_h:.0f} cm)",
    ))

    # Inner target sweep boundary (e.g. 2.6 x 2.6 m centered, leaving 0.20 m wall buffer)
    sweep_margin = float(
        summary.get("guarantee_analysis", {}).get("config", {}).get("hard_wall_margin_cm", 20.0)
    )
    if sweep_margin > 0.0 and (ws_w - 2.0 * sweep_margin) > 0.0 and (ws_h - 2.0 * sweep_margin) > 0.0:
        sw_w = ws_w - 2.0 * sweep_margin
        sw_h = ws_h - 2.0 * sweep_margin
        ax.add_patch(patches.Rectangle(
            (sweep_margin, sweep_margin), sw_w, sw_h,
            linewidth=2.2, linestyle="--", edgecolor="#d97706", facecolor="none", zorder=6,
            label=f"Sweep Boundary ({sw_w/100:.1f}x{sw_h/100:.1f} m)",
        ))

    # Coverage grid (covered vs uncovered, optionally split into prior vs cover-up fill)
    prior_covered = None
    if prior_dir:
        prior_npz = Path(prior_dir) / "hw5_coverage_grid.npz"
        if prior_npz.exists() and covered is not None:
            prior_data = np.load(prior_npz)
            if "covered" in prior_data and prior_data["covered"].shape == covered.shape:
                prior_covered = prior_data["covered"].astype(bool)

    if covered is not None and x_centers is not None and y_centers is not None:
        rgb = np.zeros((covered.shape[0], covered.shape[1], 4), dtype=float)
        # Uncovered reachable: subtle warm gray/pink tint
        rgb[~covered] = [0.95, 0.88, 0.88, 0.55]
        if reachable_mask is not None:
            rgb[(~covered) & (~reachable_mask)] = [0.85, 0.87, 0.90, 0.50]

        if prior_covered is not None:
            initial_mask = covered & prior_covered
            fill_mask = covered & (~prior_covered)
            rgb[initial_mask] = [0.20, 0.78, 0.48, 0.42]
            rgb[fill_mask] = [0.98, 0.75, 0.14, 0.75]
        else:
            rgb[covered] = [0.20, 0.78, 0.48, 0.45]

        ax.imshow(
            rgb,
            origin="lower",
            extent=[0.0, covered.shape[1] * cell_size_cm, 0.0, covered.shape[0] * cell_size_cm],
            interpolation="nearest",
            zorder=2,
        )
        # Legend proxy handles
        if prior_covered is not None:
            ax.fill([], [], facecolor=(0.20, 0.78, 0.48, 0.55), edgecolor="none", label="Initially Covered (hw5_results)")
            ax.fill([], [], facecolor=(0.98, 0.75, 0.14, 0.85), edgecolor="none", label="Filled In by Cover-Up")
        else:
            ax.fill([], [], facecolor=(0.20, 0.78, 0.48, 0.55), edgecolor="none", label="Covered Region")
        ax.fill([], [], facecolor=(0.95, 0.88, 0.88, 0.75), edgecolor="none", label="Uncovered Region")

    # Planned square-spiral trajectory (robot geometric center is axis-aligned; camera swings 9.5 cm on turns)
    if planned_wps is not None and len(planned_wps) > 0:
        px_col, py_col = (2, 3) if planned_wps.shape[1] >= 4 else (0, 1)
        ax.plot(
            planned_wps[:, px_col], planned_wps[:, py_col],
            color="#0284c7", linestyle="--", linewidth=1.6, alpha=0.85, zorder=5,
            label=f"Planned Square Spiral ({len(planned_wps)} WPs)",
        )

    # Actual estimated trajectory
    if traj["x_cm"]:
        ax.plot(
            traj["x_cm"], traj["y_cm"],
            color="#1d4ed8", linewidth=2.4, zorder=7,
            label="SLAM Estimated Trajectory",
        )
        ax.scatter(traj["x_cm"][0], traj["y_cm"][0], s=110, color="#16a34a", edgecolors="black", zorder=9, label="Start")
        ax.scatter(traj["x_cm"][-1], traj["y_cm"][-1], s=120, marker="D", color="#9333ea", edgecolors="black", zorder=9, label="Final Pose")

        # Robot footprint at final pose (16x19 cm, camera at front edge center)
        fx, fy, fyaw = traj["x_cm"][-1], traj["y_cm"][-1], traj["yaw_rad"][-1]
        corners = _footprint_corners(fx, fy, fyaw, 16.0, 19.0)
        ax.add_patch(patches.Polygon(
            corners, closed=True, linewidth=2.0, edgecolor="#b91c1c", facecolor="#fca5a5", alpha=0.65, zorder=10,
            label="Robot Footprint (16x19 cm)",
        ))
        ax.scatter(fx, fy, s=45, color="#991b1b", zorder=11, label="Camera Reference Point")
        ax.arrow(
            fx, fy, 12.0 * math.cos(fyaw), 12.0 * math.sin(fyaw),
            head_width=3.5, head_length=3.5, fc="#991b1b", ec="#991b1b", zorder=11,
        )

    # Configured landmarks (placeholder or surveyed)
    surveyed = bool(cfg_data.get("surveyed", False))
    cfg_lms = cfg_data.get("landmarks", [])
    plotted_cfg_lbl = False
    for lm in cfg_lms:
        lx, ly = float(lm["x_m"]) * 100.0, float(lm["y_m"]) * 100.0
        fam = str(lm["family"])
        tid = int(lm["id"])
        is_ph = bool(lm.get("placeholder", not surveyed))
        lbl = ("Configured Tags (Placeholder)" if is_ph else "Surveyed AprilTags") if not plotted_cfg_lbl else None
        plotted_cfg_lbl = True
        ax.scatter(
            lx, ly, marker="s", s=70,
            facecolors="none" if is_ph else "#f59e0b",
            edgecolors="#64748b" if is_ph else "#92400e",
            linewidths=1.5, zorder=6, label=lbl,
        )
        ax.annotate(f"{fam}:{tid}", (lx, ly), xytext=(4, 4), textcoords="offset points", fontsize=7, color="#475569", zorder=8)

    # SLAM-estimated landmarks
    plotted_slam_lbl = False
    for lm in slam_lms:
        lx, ly = lm["x_cm"], lm["y_cm"]
        lbl = "SLAM Estimated Landmarks" if not plotted_slam_lbl else None
        plotted_slam_lbl = True
        ax.scatter(lx, ly, marker="^", s=95, color="#ea580c", edgecolors="black", linewidths=0.8, zorder=12, label=lbl)
        ell = patches.Ellipse(
            (lx, ly),
            width=max(2.0, 4.0 * lm["sigma_x_cm"]),
            height=max(2.0, 4.0 * lm["sigma_y_cm"]),
            edgecolor="#ea580c", facecolor="none", linestyle=":", linewidth=1.1, zorder=11,
        )
        ax.add_patch(ell)
        ax.annotate(
            f"SLAM {lm['family']}:{lm['tag_id']}",
            (lx, ly), xytext=(5, -9), textcoords="offset points",
            fontsize=7.5, fontweight="bold", color="#9a3412", zorder=13,
        )

    ax.set_title(
        "HW5 SLAM Square-Spiral Coverage",
        fontsize=12, fontweight="bold", pad=12,
    )
    ax.set_xlabel("X (cm)")
    ax.set_ylabel("Y (cm)")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.5, framealpha=0.95)

    map_plot_path = out_dir / "hw5_coverage_visualization.png"
    fig.tight_layout()
    fig.savefig(map_plot_path, dpi=150, bbox_inches="tight")
    if interactive:
        plt.pause(0.05)
    else:
        plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Coverage & Localization Uncertainty Over Time
    # -------------------------------------------------------------------------
    fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), dpi=130, sharex=True)
    if traj["timestamp_s"]:
        t0 = traj["timestamp_s"][0]
        ts = [t - t0 for t in traj["timestamp_s"]]
        ax1.plot(ts, traj["coverage_pct"], color="#059669", linewidth=2.2, label="Total Workspace Coverage (%)")
        ax1.plot(ts, traj["reachable_coverage_pct"], color="#0284c7", linestyle="--", linewidth=1.8, label="Reachable Area Coverage (%)")
        ax1.set_ylabel("Coverage (%)")
        ax1.set_ylim(0, 105)
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(loc="lower right")
        ax1.set_title("HW5 Coverage Progress & SLAM Uncertainty Over Time")

        ax2.plot(ts, traj["sigma_pos_cm"], color="#dc2626", linewidth=1.8, label="Position Uncertainty sigma_pos (cm)")
        ax2.set_ylabel("sigma_pos (cm)", color="#dc2626")
        ax2.set_xlabel("Elapsed Time (s)")
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2b = ax2.twinx()
        ax2b.plot(ts, traj["sigma_theta_deg"], color="#7c3aed", linestyle="--", linewidth=1.5, label="Heading sigma_theta (deg)")
        ax2b.set_ylabel("sigma_theta (deg)", color="#7c3aed")
    elif cov_hist is not None and len(cov_hist) > 0:
        ts = cov_hist[:, 0] - cov_hist[0, 0]
        ax1.plot(ts, cov_hist[:, 1], color="#059669", linewidth=2.2, label="Total Coverage (%)")
        ax1.set_ylabel("Coverage (%)")
        ax1.set_ylim(0, 105)

    time_plot_path = out_dir / "hw5_coverage_over_time.png"
    fig2.tight_layout()
    fig2.savefig(time_plot_path, dpi=130)
    if not interactive:
        plt.close(fig2)

    return map_plot_path, time_plot_path


def main(args=None):
    parser = argparse.ArgumentParser(description="HW5 Coverage & Trajectory Visualizer")
    parser.add_argument("--output-dir", default="hw5_results", help="Directory containing HW5 run outputs")
    parser.add_argument("--landmarks-config", default=None, help="Path to hw5_landmarks.json")
    parser.add_argument("--prior-dir", default=None, help="Optional prior run directory to highlight initial vs cover-up cells")
    parser.add_argument("--watch", action="store_true", help="Continuously refresh plots while robot runs")
    parser.add_argument("--interval", type=float, default=2.0, help="Refresh interval seconds in --watch mode")
    parsed, _ = parser.parse_known_args(args=args)

    if not parsed.watch:
        map_p, time_p = render_hw5_report_plots(
            parsed.output_dir,
            parsed.landmarks_config,
            interactive=False,
            prior_dir=parsed.prior_dir,
        )
        print(f"Saved HW5 plots:\n  {map_p}\n  {time_p}")
        return

    print(f"Watching {parsed.output_dir} every {parsed.interval:.1f}s (Ctrl-C to stop)...")
    try:
        while True:
            render_hw5_report_plots(
                parsed.output_dir,
                parsed.landmarks_config,
                interactive=False,
                prior_dir=parsed.prior_dir,
            )
            time.sleep(parsed.interval)
    except KeyboardInterrupt:
        print("Stopped watching.")


if __name__ == "__main__":
    main()
