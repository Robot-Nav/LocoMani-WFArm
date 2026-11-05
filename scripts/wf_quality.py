"""Physical acceptance metrics shared by Isaac Lab and MuJoCo evaluation."""

import numpy as np
from functools import lru_cache
import importlib.util
from pathlib import Path

CASE_NAMES = ("stand", "forward", "reverse", "turn", "combined", "manipulate")
QUALITY_PROTOCOL = "wf_quality_v3_cycle_force_both_yaw"
SUPPORT_FORCE_WINDOW_S = .02

LOWER_LIMITS = {"min_wheel_contact_fraction": .98, "min_four_wheel_contact_fraction": .95}
UPPER_LIMITS = {
    "max_continuous_unloaded_s": .2, "airborne_spin_rms_rad_s": .5,
    "max_standing_wheel_rms_rad_s": .6, "contact_slip_rms_m_s": .08,
    "wheel_acceleration_rms_rad_s2": 180., "wheel_target_rate_rms_rad_s2": 80.,
    "max_case_linear_error_rms_m_s": .10, "max_case_yaw_error_rms_rad_s": .15,
    "max_case_tcp_error_rms_m": .03, "max_case_orientation_error_rms_rad": .15,
    "max_case_gripper_error_rms_m": .005,
}


def acceptance_loss(report):
    """Rank rejected candidates for recovery; never replace the pass/fail gates."""
    if report.get("fatal_error") or not report.get("metrics"):
        return float("inf")
    values = report["metrics"]
    loss = sum(not passed for passed in report["gates"].values())
    loss += sum(max(0., (limit - values[name]) / limit) for name, limit in LOWER_LIMITS.items())
    loss += sum(max(0., values[name] / limit - 1.) for name, limit in UPPER_LIMITS.items())
    return loss + values["terminations"]


@lru_cache(maxsize=1)
def default_tcp_position():
    """Read private-model FK defaults only when constructing physical test commands."""
    path = Path(__file__).resolve().parents[1] / 'source/LocoMani-WFArm/LeggedManip_Lab/assets/wf_arm_tbot/robot_spec.py'
    spec = importlib.util.spec_from_file_location('wf_quality_robot_spec', path)
    robot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(robot)
    return robot.DEFAULT_TCP_POS_ARM_BASE


def case_commands(speed, yaw, mode, time_s, seeds=3):
    velocity = np.array([[0, 0, 0], [speed, 0, 0], [-speed, 0, 0], [0, 0, yaw],
                         [0.7 * speed, 0, 0.5 * yaw], [0, 0, 0]], dtype=float)
    x, y, z = default_tcp_position()
    position = np.tile([x, y, 1.24 if mode == "wbc" else z], (6, 1))
    opening = np.full(6, 0.04)
    if int(time_s // 4) % 2:
        position[5] = [0.46, 0.0, 1.27 if mode == "wbc" else 0.70]
        opening[5] = 0.07
    else:
        position[5] = [0.38, -0.12, 1.16 if mode == "wbc" else 0.61]
        opening[5] = 0.02
    return np.tile(velocity, (seeds, 1)), np.tile(position, (seeds, 1)), np.tile(opening, seeds)


class QualityReport:
    def __init__(self, force_window_s=None, switch_period_s=4.,surface_contacts=False):
        self.samples = []
        self.terminations = 0
        self.force_window_s = force_window_s
        self.switch_period_s=switch_period_s
        self.surface_contacts=surface_contacts

    def add(self, **sample):
        sample = {key: np.asarray(value) for key, value in sample.items()}
        if not all(np.isfinite(value).all() for value in sample.values()):
            raise ValueError("Non-finite evaluation sample")
        self.samples.append(sample)

    def save_trace(self, path):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **{key: np.stack([s[key] for s in self.samples]) for key in self.samples[0]})

    def summarize(self):
        if not self.samples:
            return dict(passed=False, reason="No evaluation samples")
        data = {key: np.stack([sample[key] for sample in self.samples]) for key in self.samples[0]}
        time = data["time"].reshape(-1)
        keep = time >= 2.0
        tracking = keep if self.switch_period_s is None else keep & ((time % self.switch_period_s) >= 0.6)
        if not keep.any() or not tracking.any():
            return dict(passed=False, reason="Rollout too short for settled measurements")
        support = data["force_z"][keep] > 5
        if not self.surface_contacts:support &= data["clearance"][keep] <= .005
        wheel = data["wheel_speed"][keep]
        contact_fraction = support.mean(axis=0)
        all_contact = support.all(axis=-1).mean(axis=0)
        run = np.zeros_like(support[0], dtype=int)
        longest = run.copy()
        for contacts in support:
            run = np.where(contacts, 0, run + 1)
            longest = np.maximum(longest, run)
        contact_slip = np.linalg.norm(data["slip_xy"][keep], axis=-1)
        contact_slip_rms = float(np.sqrt((contact_slip**2 * support).sum() / max(support.sum(), 1)))
        stand_case = np.arange(wheel.shape[1]) % 6 == 0
        stand_speed_rms = np.sqrt(np.mean(wheel[:, stand_case] ** 2, axis=0))
        metrics = dict(
            min_wheel_contact_fraction=float(contact_fraction.min()),
            min_four_wheel_contact_fraction=float(all_contact.min()),
            max_continuous_unloaded_s=float(longest.max() * .02),
            airborne_spin_rms_rad_s=float(np.sqrt(np.mean(wheel**2 * ~support))),
            max_standing_wheel_rms_rad_s=float(stand_speed_rms.max()),
            contact_slip_rms_m_s=contact_slip_rms,
            wheel_acceleration_rms_rad_s2=float(np.sqrt(np.mean(data["wheel_acc"][keep]**2))),
            wheel_target_rate_rms_rad_s2=float(np.sqrt(np.mean(data["wheel_target_rate"][tracking]**2))),
            max_case_linear_error_rms_m_s=float(np.sqrt(np.mean(data["linear_error"][tracking]**2, axis=0)).max()),
            max_case_yaw_error_rms_rad_s=float(np.sqrt(np.mean(data["yaw_error"][tracking]**2, axis=0)).max()),
            max_case_tcp_error_rms_m=float(np.sqrt(np.mean(data["tcp_error"][tracking]**2, axis=0)).max()),
            max_case_orientation_error_rms_rad=float(np.sqrt(np.mean(data["orientation_error"][tracking]**2, axis=0)).max()),
            max_case_gripper_error_rms_m=float(np.sqrt(np.mean(data["gripper_error"][tracking]**2, axis=0)).max()),
            terminations=int(self.terminations),
        )
        airborne=~support
        metrics['airborne_spin_conditional_rms_rad_s']=float(np.sqrt((wheel**2*airborne).sum()/max(airborne.sum(),1)))
        metrics['max_env_airborne_spin_time_rms_rad_s']=float(np.sqrt(np.mean(wheel**2*airborne,axis=(0,2))).max())
        gates = dict(
            contacts=metrics["min_wheel_contact_fraction"] >= .98,
            four_wheels=metrics["min_four_wheel_contact_fraction"] >= .95,
            no_persistent_lift=metrics["max_continuous_unloaded_s"] <= .2,
            no_air_spin=metrics["airborne_spin_rms_rad_s"] <= .5,
            standstill=metrics["max_standing_wheel_rms_rad_s"] <= .6,
            slip=metrics["contact_slip_rms_m_s"] <= .08,
            wheel_acceleration=metrics["wheel_acceleration_rms_rad_s2"] <= 180,
            wheel_target_smoothness=metrics["wheel_target_rate_rms_rad_s2"] <= 80,
            velocity=metrics["max_case_linear_error_rms_m_s"] <= .10,
            yaw=metrics["max_case_yaw_error_rms_rad_s"] <= .15,
            tcp=metrics["max_case_tcp_error_rms_m"] <= .03,
            orientation=metrics["max_case_orientation_error_rms_rad"] <= .15,
            gripper=metrics["max_case_gripper_error_rms_m"] <= .005,
            no_termination=not self.terminations,
        )
        by_case = {}
        for index, name in enumerate(CASE_NAMES):
            select = np.arange(wheel.shape[1]) % 6 == index
            supported = support[:, select]
            by_case[name] = dict(
                max_env_linear_error_rms_m_s=float(np.sqrt(np.mean(data["linear_error"][tracking][:, select]**2, axis=0)).max()),
                max_env_yaw_error_rms_rad_s=float(np.sqrt(np.mean(data["yaw_error"][tracking][:, select]**2, axis=0)).max()),
                max_env_tcp_error_rms_m=float(np.sqrt(np.mean(data["tcp_error"][tracking][:, select]**2, axis=0)).max()),
                contact_slip_rms_m_s=float(np.sqrt((contact_slip[:, select]**2 * supported).sum() / max(supported.sum(), 1))),
                min_wheel_contact_fraction=float(supported.mean(axis=0).min()),
                four_wheel_contact_fraction=float(supported.all(axis=-1).mean()),
                wheel_speed_mean_rad_s=wheel[:, select].mean(axis=(0, 1)).tolist(),
                wheel_acceleration_rms_rad_s2=float(np.sqrt(np.mean(data["wheel_acc"][keep][:, select]**2))),
                wheel_force_p01_p10_p50_n=np.quantile(data["force_z"][keep][:, select], [.01, .1, .5], axis=(0, 1)).tolist(),
                wheel_max_clearance_m=data["clearance"][keep][:, select].max(axis=(0, 1)).tolist(),
            )
            if "wheel_camber" in data:
                angles = np.rad2deg(data["wheel_camber"][keep][:, select])
                by_case[name]["wheel_mean_camber_deg"] = angles.mean(axis=(0, 1)).tolist()
                by_case[name]["wheel_max_camber_deg"] = angles.max(axis=(0, 1)).tolist()
            if "base_velocity_xy_yaw" in data:
                by_case[name]["mean_base_velocity_xy_yaw"] = data["base_velocity_xy_yaw"][keep][:, select].mean(axis=(0, 1)).tolist()
        instantaneous = {}
        if "instantaneous_force_z" in data:
            raw_support = data["instantaneous_force_z"][keep] > 5
            if not self.surface_contacts:raw_support &= data["clearance"][keep] <= .005
            instantaneous = dict(
                min_wheel_contact_fraction=float(raw_support.mean(axis=0).min()),
                min_four_wheel_contact_fraction=float(raw_support.all(axis=-1).mean(axis=0).min()),
                max_wheel_clearance_m=float(data["clearance"][keep].max()),
                wheel_contact_fraction_by_environment=raw_support.mean(axis=0).tolist(),
            )
        return dict(passed=all(gates.values()), gates=gates, metrics=metrics, by_case=by_case,
                    evaluation_protocol=QUALITY_PROTOCOL if self.force_window_s == SUPPORT_FORCE_WINDOW_S else "instantaneous_force_diagnostic",
                    support_force_window_s=self.force_window_s, instantaneous_contact_diagnostics=instantaneous,
                    wheel_contact_fraction_by_environment=contact_fraction.tolist(),
                    cases=list(CASE_NAMES), sample_count=len(self.samples),
                    notes="Exclude initial 2 s; exclude 0.6 s after target switches from tracking/smoothness only. Contact and spin gates include switches.")
