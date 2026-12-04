"""HW5 Cover-Up Node: resumes missed-spot cleanup directly from a prior run's end pose and coverage grid."""

import csv
import json
import math
from pathlib import Path
from typing import Dict

import numpy as np

from robot_testing.hw3_ekf_slam import wrap_angle
from robot_testing.hw5_control import ExternalShutdownException, HW5ControlNode

try:
    import rclpy
except ImportError:
    rclpy = None


def read_last_pose_from_trajectory(traj_csv_path: str) -> Dict[str, float]:
    """Return the final recorded (x_cm, y_cm, yaw_rad, yaw_deg) from an HW5 trajectory CSV."""
    path = Path(traj_csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Prior trajectory file not found: {path}")

    last_row = None
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row and row.get("x_cm") is not None and row.get("y_cm") is not None:
                last_row = row

    if last_row is None:
        raise ValueError(f"No pose rows found in prior trajectory CSV: {path}")

    x_cm = float(last_row["x_cm"])
    y_cm = float(last_row["y_cm"])
    if last_row.get("yaw_rad") not in (None, ""):
        yaw_rad = wrap_angle(float(last_row["yaw_rad"]))
        yaw_deg = math.degrees(yaw_rad)
    elif last_row.get("yaw_deg") not in (None, ""):
        yaw_deg = float(last_row["yaw_deg"])
        yaw_rad = wrap_angle(math.radians(yaw_deg))
    else:
        raise ValueError(f"Final trajectory row missing yaw_rad/yaw_deg in: {path}")

    return {
        "x_cm": x_cm,
        "y_cm": y_cm,
        "yaw_rad": yaw_rad,
        "yaw_deg": yaw_deg,
    }


def load_prior_run_state(prior_dir: str) -> dict:
    """Load final pose and covered grid mask from a completed HW5 output directory."""
    pdir = Path(prior_dir)
    if not pdir.is_dir():
        raise FileNotFoundError(f"Prior results directory not found: {pdir}")

    npz_path = pdir / "hw5_coverage_grid.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Prior coverage grid not found: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        if "covered" not in data:
            raise ValueError(f"Missing 'covered' array in {npz_path}")
        covered = np.asarray(data["covered"], dtype=bool).copy()

    pose = read_last_pose_from_trajectory(str(pdir / "hw5_trajectory.csv"))

    summary = {}
    summary_path = pdir / "hw5_summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    return {
        "prior_dir": str(pdir),
        "covered": covered,
        "start_x_cm": pose["x_cm"],
        "start_y_cm": pose["y_cm"],
        "start_yaw_rad": pose["yaw_rad"],
        "start_yaw_deg": pose["yaw_deg"],
        "prior_summary": summary,
    }


def format_coverup_seed_summary(coordinator, prior: dict, output_dir: str) -> str:
    """Format a concise status summary string when seeding cover-up mode from a prior run."""
    return (
        f"HW5 Cover-Up seeded from '{prior['prior_dir']}' | start=({prior['start_x_cm']:.2f}, "
        f"{prior['start_y_cm']:.2f} cm, {prior['start_yaw_deg']:.2f} deg) | "
        f"reachable={coordinator.tracker.reachable_coverage_percentage:.1f}% "
        f"(sweep_zone={coordinator.tracker.sweep_zone_coverage_percentage:.1f}%, "
        f"uncovered_reachable={coordinator.tracker.uncovered_interior_cells()} cells) -> output='{output_dir}'"
    )


class HW5CoverupNode(HW5ControlNode):
    """Runs missed-spot cleanup starting in place from a prior HW5 run without re-running the spiral."""

    def __init__(self, node_name: str = "hw5_coverup"):
        super().__init__(node_name=node_name)

    def _default_param_overrides(self) -> Dict[str, object]:
        return {
            "output.output_dir": "hw5_coverup_results",
            "coverage.stop_on_coverage_threshold": False,
            "coverage.cleanup_enabled": True,
            "coverage.cleanup_target_reachable_pct": 99.5,
            "coverage.max_cleanup_targets": 40,
            "slam.min_landmarks_for_init": 1,
            "slam.min_visual_updates_for_init": 1,
        }

    def _declare_parameters(self):
        super()._declare_parameters()
        self.declare_parameter("prior_dir", "hw5_results")

    def _before_mission_start(self):
        prior_dir = str(self.get_parameter("prior_dir").value)
        self._prior_dir_for_plots = prior_dir
        if self.output_dir.resolve() == Path(prior_dir).resolve():
            raise ValueError(
                f"Cover-up output_dir ({self.output_dir}) must differ from prior_dir ({prior_dir}) "
                "to avoid overwriting prior results."
            )

        prior = load_prior_run_state(prior_dir)
        self.coordinator.seed_coverup_state(
            prior["covered"],
            prior["start_x_cm"],
            prior["start_y_cm"],
            prior["start_yaw_rad"],
        )
        self.get_logger().info(format_coverup_seed_summary(self.coordinator, prior, str(self.output_dir)))


def main(args=None):
    if rclpy is None:
        raise RuntimeError("ROS 2 (rclpy) is required to run hw5_coverup")
    rclpy.init(args=args)
    node = HW5CoverupNode()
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
