"""Run WF training in order, advancing only after physical rollout acceptance.

Stable Flat -> Flat speed curriculum -> independently initialized WBC and its
speed curriculum. Failed gates never publish a checkpoint or unlock a stage.
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import re
import shutil
import subprocess
import sys
import traceback
import time
import fcntl
from contextlib import contextmanager
from zoneinfo import ZoneInfo

from wf_quality import QUALITY_PROTOCOL, SUPPORT_FORCE_WINDOW_S, acceptance_loss

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "logs/wf_training_sequence"


@contextmanager
def isaac_gpu_slot(update,slots=2):
    """Bound simultaneous simulator processes across cooperating workflows."""
    folder=ROOT/'logs/wf_runtime/gpu_slots';folder.mkdir(parents=True,exist_ok=True)
    lease=None
    while lease is None:
        for index in range(slots):
            candidate=(folder/f'isaac_{index}.lock').open('a+')
            try:fcntl.flock(candidate.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:candidate.close();continue
            lease=candidate;lease.seek(0);lease.truncate();lease.write(str(os.getpid()));lease.flush();break
        if lease is None:
            update(waiting_for_gpu_slot=True);time.sleep(5)
    update(waiting_for_gpu_slot=False)
    try:yield
    finally:
        lease.seek(0);lease.truncate();fcntl.flock(lease.fileno(),fcntl.LOCK_UN);lease.close()


def process_failure(tail):
    """Known unrecoverable CUDA contexts need a fresh simulator process."""
    for message in ("PhysX Internal CUDA error", "CUDA error: an illegal memory access",
                    "CUDA out of memory", "device-side assert triggered"):
        if message in tail:
            return message
    return None


def stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def yaw_assistance_schedule(iterations, speed, enabled):
    """Fade training assistance over four 500-update blocks; never use at speed."""
    if not enabled or speed > .2:
        return 0.
    return max(0, 4 - iterations // 500) / 10.


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def validate_reports(reports):
    required = {"isaac", "mujoco", "isaac_negative_yaw", "mujoco_negative_yaw"}
    if not required.issubset(reports):
        raise RuntimeError("Full acceptance requires both simulators and both yaw directions")
    for name in required:
        result = json.loads(Path(reports[name]).read_text())
        if (not result.get("passed") or result.get("evaluation_protocol") != QUALITY_PROTOCOL
                or result.get("support_force_window_s") != SUPPORT_FORCE_WINDOW_S):
            raise RuntimeError("Full acceptance requires passed reports using the same 20ms support-force protocol")


class Sequence:
    def __init__(self, args):
        self.args = args
        self.run_id = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d_%H-%M-%S")
        self.directory = BASE / self.run_id
        self.directory.mkdir(parents=True)
        self.state = dict(status="starting", started_at=stamp(), workflow_pid=os.getpid(),
                          target_speed_m_s=args.target_speed, reward_version=getattr(args, "reward_version", "support_v7"),
                          minimum_wheel_force_n=getattr(args, "minimum_wheel_force", 20.),
                          yaw_limit_rad_s=getattr(args, "yaw_limit", .2),
                          keep_training=getattr(args, "keep_training", False), stages=[])
        self.state["yaw_assist_curriculum"] = getattr(args, "yaw_assist_curriculum", False)
        self.state["evaluation_protocol"] = QUALITY_PROTOCOL
        self.state["evaluation_seeds"] = getattr(args, "evaluation_seeds", 3)
        self.state["wbc_transfer_profile"] = getattr(args, "wbc_transfer_profile", False)
        self.child = None
        self.update()

    def update(self, **changes):
        self.state.update(changes)
        self.state["updated_at"] = stamp()
        write_json(self.directory / "status.json", self.state)
        write_json(BASE / "latest_status.json", self.state | {"directory": str(self.directory)})

    def execute(self, arguments, log_path, isaac=False):
        if isaac:
            with isaac_gpu_slot(self.update):return self._execute(arguments,log_path,isaac=True)
        return self._execute(arguments,log_path,isaac=False)

    def _execute(self, arguments, log_path, isaac=False):
        if isaac:
            # Inherit the caller's Isaac runtime; optionally source a local setup.
            # Pass paths as arguments so spaces and shell metacharacters stay literal.
            command = ["/bin/bash", "-c",
                       'if [ -n "$1" ]; then source "$1" || exit; fi\n'
                       'export PYTHONPATH="$2${PYTHONPATH:+:$PYTHONPATH}"\n'
                       'export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"\n'
                       'shift 2\nexec "$@"', "wf-stage",
                       os.environ.get("WF_ISAAC_SETUP", ""),
                       str(ROOT / "source/LocoMani-WFArm"), self.args.train_python, *arguments]
        else:
            command = [self.args.mujoco_python, *arguments]
        if log_path.exists():
            attempt=1
            archive=log_path.with_name(f'{log_path.stem}_previous{attempt:03d}{log_path.suffix}')
            while archive.exists():
                attempt+=1;archive=log_path.with_name(f'{log_path.stem}_previous{attempt:03d}{log_path.suffix}')
            shutil.copy2(log_path,archive)
        with log_path.open("w") as log:
            self.child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL, start_new_session=True)
            self.update(child_pid=self.child.pid, current_log=str(log_path), command=arguments,
                        last_exit_code=None, last_process_error=None,training_iteration=None,training_chunk_end_iteration=None)
            progress_at = time.monotonic()
            last_iteration = None
            while True:
                try:
                    code = self.child.wait(timeout=20)
                    break
                except subprocess.TimeoutExpired:
                    with log_path.open("rb") as progress:
                        progress.seek(max(0, log_path.stat().st_size - 16000))
                        tail = progress.read().decode(errors="replace")
                    iterations = re.findall(r"Learning iteration\s+(\d+)/(\d+)", tail)
                    if iterations:
                        current, total = iterations[-1]
                        if current != last_iteration:
                            progress_at = time.monotonic()
                            last_iteration = current
                        self.update(training_iteration=int(current), training_chunk_end_iteration=int(total))
                    else:
                        self.update()
                    failure = process_failure(tail)
                    fatal_evaluator = (self.state.get('activity')=='evaluating' and '"fatal_error":' in tail and not failure)
                    stale = (time.monotonic() - progress_at > 180 if iterations
                             else time.time() - log_path.stat().st_mtime > 300)
                    if failure or stale or fatal_evaluator:
                        failure = failure or ('Evaluator reported a fatal error' if fatal_evaluator else "Simulator made no progress before watchdog timeout")
                        self.update(last_process_error=failure)
                        try:
                            os.killpg(self.child.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        self.child.wait()
                        code = 71 if fatal_evaluator else 70
                        break
            with log_path.open("rb") as final_log:
                final_log.seek(max(0, log_path.stat().st_size - 16000))
                failure = process_failure(final_log.read().decode(errors="replace"))
            if failure:
                self.update(last_process_error=failure)
                code = 70
            elif isaac and code in (-11,-6,139,134):
                self.update(last_process_error=f'Isaac native process crash (exit {code}); restart with a fresh simulator')
                code=70
            self.child = None
            self.update(child_pid=None, last_exit_code=code)
        return code

    def evaluate(self, checkpoint, mode, speed, yaw, label):
        accepted = True
        reports = {}
        for backend, mirror in (("isaac", False), ("mujoco", False), ("isaac", True), ("mujoco", True)):
            key = backend + ("_negative_yaw" if mirror else "")
            report = self.directory / f"{label}_{key}.json"
            command = [str(ROOT / "scripts/evaluate_wf.py"), "--backend", backend, "--checkpoint", str(checkpoint),
                       "--mode", mode, "--speed", str(speed), "--yaw", str(yaw), "--duration", "12",
                       "--seeds", str(self.state["evaluation_seeds"]),
                       "--report", str(report), "--device", "cuda:0"]
            if mirror:
                command.append("--mirror-yaw")
            self.update(activity="evaluating", evaluation_backend=backend, evaluation_yaw_direction=-1 if mirror else 1)
            for attempt in range(4):
                log = report.with_suffix(".log") if not attempt else report.with_name(f"{report.stem}_retry{attempt}.log")
                code = self.execute(command, log, isaac=backend == "isaac")
                if code != 70 or not getattr(self.args, "keep_training", False) or attempt == 3:
                    break
                self.state.setdefault("process_restarts", []).append(dict(
                    at=stamp(), activity="evaluating", backend=backend,
                    reason=self.state.get("last_process_error"), log=str(log), checkpoint=str(checkpoint)))
                self.update(activity="restarting_evaluation")
            if code not in (0, 2) or not report.is_file():
                raise RuntimeError(f"{backend} evaluation crashed (exit {code}); inspect {report.with_suffix('.log')}")
            result = json.loads(report.read_text())
            if result.get("fatal_error"):
                raise RuntimeError(f"{backend} evaluation error: {result['fatal_error']}; inspect {report.with_suffix('.log')}")
            accepted = accepted and bool(result["passed"]) and code == 0
            reports[key] = str(report)
            self.update(last_evaluation=result, evaluation_reports=reports)
        return accepted, reports

    def approve_stage(self, record, checkpoint, reports):
        validate_reports(reports)
        record.update(status="approved", finished_at=stamp(), checkpoint=str(checkpoint))
        mode = record["mode"]
        approval = dict(checkpoint=str(checkpoint), mode=mode, speed_limit_m_s=record["speed_m_s"],
                        yaw_limit_rad_s=record["yaw_rad_s"], approved_at=stamp(),
                        status="approved", yaw_directions=[-1, 1],
                        evaluation_protocol=QUALITY_PROTOCOL, evaluation_seeds=self.state["evaluation_seeds"],
                        support_force_window_s=SUPPORT_FORCE_WINDOW_S,
                        reward_version=self.state["reward_version"], reports=reports, workflow=str(self.directory))
        write_json(BASE / f"approved_{mode}.json", approval)
        self.update(**{f"approved_{mode}": approval})
        return checkpoint

    def stage(self, mode, stage, speed, checkpoint, min_iterations, max_iterations):
        stage_id = f"{mode}_{stage}_{speed:.1f}"
        yaw = self.state["yaw_limit_rad_s"]
        version = self.state["reward_version"]
        experiment = f"wf_arm_tbot_{mode}_{'support' if speed == .2 else 'speed'}_{version.removeprefix('support_')}"
        record = dict(id=stage_id, mode=mode, stage=stage, speed_m_s=speed, yaw_rad_s=yaw,
                      status="training", initialized_from=str(checkpoint) if checkpoint else None,
                      requested_minimum_wheel_force_n=self.state["minimum_wheel_force_n"],
                      iterations=0, started_at=stamp(), evaluations=[], recoveries=[])
        self.state["stages"].append(record)
        self.update(status="running", current_stage=stage_id, activity="training")
        keep_training = getattr(self.args, "keep_training", False)
        budget_end = max_iterations
        best_checkpoint = None
        best_loss = float("inf")
        process_restarts = 0
        consecutive_restarts = 0
        if checkpoint and stage == "stable" and getattr(self.args, "verify_initial", False):
            # Existing trained policies may already satisfy every physical gate.
            # Keep this measured starting point when further PPO regresses.
            passed, reports = self.evaluate(checkpoint, mode, speed, yaw, f"{stage_id}_initial")
            loss = sum(acceptance_loss(json.loads(Path(path).read_text())) for path in reports.values())
            record["evaluations"].append(dict(iterations=0, passed=passed, reports=reports, acceptance_loss=loss,
                                               source="Previously trained initial checkpoint"))
            best_checkpoint, best_loss = checkpoint, loss
            record.update(best_checkpoint=str(checkpoint), best_acceptance_loss=loss)
            self.update()
            if passed:
                return self.approve_stage(record, checkpoint, reports)
        while keep_training or record["iterations"] < max_iterations:
            if record["iterations"] >= budget_end:
                # Revisit the best independently measured policy after each
                # unsuccessful budget, instead of drifting from a regression.
                checkpoint = best_checkpoint or checkpoint
                budget_end += max_iterations
                record["recoveries"].append(dict(at_iterations=record["iterations"],
                                                   initialized_from=str(checkpoint), best_acceptance_loss=best_loss,
                                                   reason="Continue the same stage; physical gates unchanged"))
                self.update(activity="continuing_stage", candidate_checkpoint=str(checkpoint))
            iterations = min(self.args.chunk_iterations, budget_end - record["iterations"])
            tag = f"sequence_{self.run_id}_{stage_id}_{record['iterations'] + iterations}"
            log_path = self.directory / f"{stage_id}_{record['iterations'] + iterations}_train.log"
            if process_restarts:
                tag += f"_retry{process_restarts}"
                log_path = log_path.with_name(f"{log_path.stem}_retry{process_restarts}.log")
            command = [str(ROOT / "scripts/rsl_rl/train.py"), "--task", f"WF-ARM-TBOT-{'Flat' if mode == 'flat' else 'WBC'}",
                       "--wf_stage", stage, "--wf_speed_limit", str(speed), "--num_envs", str(self.args.num_envs),
                       "--max_iterations", str(iterations), "--experiment_name", experiment, "--run_name", tag,
                       "--headless", "--device", "cuda:0", "--seed",
                       str(42 + len(record["recoveries"]) + process_restarts)]
            if checkpoint:
                command += ["--wf_init_checkpoint", str(checkpoint)]
            if mode == "wbc" and self.state["wbc_transfer_profile"]:
                command.append("--wf_transfer_profile")
            if version in ("support_v6", "support_v7"):
                command.append("--wf_bounded_policy")
                command += ["--wf_minimum_wheel_force", str(self.state["minimum_wheel_force_n"])]
                command += ["--wf_yaw_limit", str(yaw)]
                assistance = yaw_assistance_schedule(record["iterations"], speed, self.state["yaw_assist_curriculum"])
                command += ["--wf_yaw_assistance", str(assistance)]
                record["training_yaw_assistance"] = assistance
            start_iteration = int(checkpoint.stem.split("_")[-1]) if checkpoint else 0
            self.update(activity="training", candidate_checkpoint=str(checkpoint) if checkpoint else None)
            code = self.execute(command, log_path, isaac=True)
            if code == 70 and keep_training and consecutive_restarts < 3:
                process_restarts += 1
                consecutive_restarts += 1
                record.setdefault("process_restarts", []).append(dict(
                    at=stamp(), reason=self.state.get("last_process_error"), log=str(log_path),
                    initialized_from=str(checkpoint) if checkpoint else None))
                self.update(activity="restarting_training")
                continue
            if code:
                raise RuntimeError(f"Training failed (exit {code}); inspect {log_path}")
            consecutive_restarts = 0
            runs = list((ROOT / "logs/rsl_rl" / experiment).glob(f"*_{tag}"))
            if len(runs) != 1:
                raise RuntimeError(f"Expected exactly one output run for {tag}, found {runs}")
            models = list(runs[0].glob("model_*.pt"))
            if not models:
                raise RuntimeError(f"Training produced no checkpoint: {runs[0]}")
            checkpoint = max(models, key=lambda p: int(p.stem.split("_")[-1])).resolve()
            if int(checkpoint.stem.split("_")[-1]) < start_iteration + iterations - 1:
                raise RuntimeError(f"Training ended before completing the requested updates: {checkpoint}")
            if "Traceback (most recent call last)" in log_path.read_text(errors="replace"):
                raise RuntimeError(f"Training reported an exception; inspect {log_path}")
            record["iterations"] += iterations
            record["candidate_checkpoint"] = str(checkpoint)
            self.update(candidate_checkpoint=str(checkpoint))
            if record["iterations"] < min_iterations:
                continue
            label = f"{stage_id}_{record['iterations']}"
            passed, reports = self.evaluate(checkpoint, mode, speed, yaw, label)
            record["evaluations"].append(dict(iterations=record["iterations"], passed=passed, reports=reports))
            if keep_training:
                loss = sum(acceptance_loss(json.loads(Path(path).read_text())) for path in reports.values())
                record["evaluations"][-1]["acceptance_loss"] = loss
                if loss < best_loss:
                    best_loss, best_checkpoint = loss, checkpoint
                    record.update(best_checkpoint=str(checkpoint), best_acceptance_loss=loss)
                self.update()
            if passed:
                return self.approve_stage(record, checkpoint, reports)
        record.update(status="rejected", finished_at=stamp())
        raise RuntimeError(f"{stage_id} did not meet physical acceptance after {max_iterations} iterations; later stages were not started")

    def run(self):
        speeds = [value for value in (.4, .6, .8, 1.0) if value <= self.args.target_speed]
        if getattr(self.args, "start_wbc", False):
            # Recovery of a separate WBC run must not repeat Flat training or
            # bypass its target-speed acceptance. Retain the approved history.
            approval = json.loads((BASE / "approved_flat.json").read_text())
            if (approval.get("status") != "approved" or approval.get("mode") != "flat"
                    or approval["speed_limit_m_s"] < self.args.target_speed
                    or not Path(approval["checkpoint"]).is_file()):
                raise RuntimeError("Starting WBC requires an approved Flat checkpoint at the target speed")
            validate_reports(approval["reports"])
            previous = json.loads((Path(approval["workflow"]) / "status.json").read_text())
            self.state["stages"] = [record for record in previous["stages"]
                                    if record["mode"] == "flat" and record["status"] == "approved"]
            flat = Path(approval["checkpoint"])
            self.update(approved_flat=approval, inherited_flat_workflow=approval["workflow"])
        else:
            initial = getattr(self.args, "initial_flat_checkpoint", None)
            flat = self.stage("flat", "stable", .2, initial, 500, self.args.stable_max_iterations)
            for speed in speeds:
                flat = self.stage("flat", "speed", speed, flat, 500, self.args.curriculum_max_iterations)
        self.update(flat_curriculum_complete=True)
        # WBC is fresh, resumed from WBC, or explicitly affine-converted.
        # Never load raw Flat relative-Z statistics into world-height inputs.
        wbc = self.stage("wbc", "wbc", .2, getattr(self.args, "initial_wbc_checkpoint", None),
                         500, self.args.wbc_max_iterations)
        for speed in speeds:
            wbc = self.stage("wbc", "wbc", speed, wbc, 500, self.args.curriculum_max_iterations)
        self.update(status="complete", activity="finished", finished_at=stamp(),
                    flat_checkpoint=str(flat), wbc_checkpoint=str(wbc))

    def stop(self, signum, frame):
        self.update(status="interrupted", signal=signum)
        if self.child and self.child.poll() is None:
            os.killpg(self.child.pid, signal.SIGTERM)
            try:
                self.child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGKILL)
        raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-speed", type=float, choices=(.6, 1.0), default=1.0)
    parser.add_argument("--yaw-limit", type=float, default=.2,
                        help="Fixed yaw limit throughout the linear speed curriculum, in rad/s")
    parser.add_argument("--initial-flat-checkpoint", type=Path, default=None,
                        help="Optional best prior Flat checkpoint for a corrective training round")
    parser.add_argument("--start-wbc", action="store_true",
                        help="Continue WBC after verifying that Flat is already approved at the target speed")
    parser.add_argument("--initial-wbc-checkpoint", type=Path, default=None,
                        help="Optional checkpoint from the separately trained WBC run; requires --start-wbc")
    parser.add_argument("--wbc-transfer-profile", action="store_true",
                        help="Fine-tune an affine-converted WBC initializer while preserving the validated base posture")
    parser.add_argument("--reward-version", choices=("support_v7",), default="support_v7")
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--evaluation-seeds", type=int, default=3,
                        help="Number of perturbed initial states per case and yaw direction")
    parser.add_argument("--minimum-wheel-force", type=float, default=20.,
                        help="Training support load reserve per tire in N; physical acceptance gates are unchanged")
    parser.add_argument("--chunk-iterations", type=int, default=500)
    parser.add_argument("--stable-max-iterations", type=int, default=8000)
    parser.add_argument("--curriculum-max-iterations", type=int, default=4000)
    parser.add_argument("--wbc-max-iterations", type=int, default=10000)
    parser.add_argument("--keep-training", action="store_true",
                        help="Continue rejected stages beyond each budget, rolling back to the best measured policy")
    parser.add_argument("--yaw-assist-curriculum", action="store_true",
                        help="Fade training-only skid-turn assistance over 2000 updates; physical validation remains unassisted")
    parser.add_argument("--verify-initial", action="store_true",
                        help="Physically evaluate an existing trained Flat checkpoint before further PPO; advance only if both backends pass")
    parser.add_argument("--train-python", default=os.environ.get("WF_TRAIN_PYTHON", sys.executable))
    parser.add_argument("--mujoco-python", default=os.environ.get("WF_MUJOCO_PYTHON", sys.executable))
    args = parser.parse_args()
    if args.initial_flat_checkpoint:
        args.initial_flat_checkpoint = args.initial_flat_checkpoint.resolve(strict=True)
    if args.initial_wbc_checkpoint:
        if not args.start_wbc:
            parser.error("--initial-wbc-checkpoint requires --start-wbc")
        args.initial_wbc_checkpoint = args.initial_wbc_checkpoint.resolve(strict=True)
        sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
        import yaml
        from wf_training import ConfigLoader
        saved = yaml.load((args.initial_wbc_checkpoint.parent / "params/env.yaml").read_text(), Loader=ConfigLoader)
        if not saved["commands"]["ee_pose"]["world_height"]:
            parser.error("WBC continuation requires a WBC checkpoint with world-height TCP observations")
    if args.start_wbc and args.initial_flat_checkpoint:
        parser.error("--start-wbc inherits the approved Flat manifest; do not pass --initial-flat-checkpoint")
    if args.wbc_transfer_profile and (not args.initial_wbc_checkpoint or args.yaw_assist_curriculum):
        parser.error("--wbc-transfer-profile requires a WBC initializer and zero external yaw assistance")
    if min(args.num_envs, args.chunk_iterations, args.evaluation_seeds) < 1 or min(args.stable_max_iterations, args.wbc_max_iterations) < 1000:
        parser.error("Positive environments/chunks and at least 1000 iterations for stable/WBC required")
    if not 5. < args.minimum_wheel_force <= 100.:
        parser.error("Minimum wheel force must be in (5, 100] N")
    if not 0. < args.yaw_limit <= .6:
        parser.error("Yaw limit must be in (0, 0.6] rad/s")
    BASE.mkdir(parents=True, exist_ok=True)
    lock = BASE / "active.pid"
    if lock.exists():
        pid = int(lock.read_text())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            lock.unlink()
        else:
            raise RuntimeError(f"A WF sequence is already running (PID {pid})")
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    sequence = Sequence(args)
    signal.signal(signal.SIGINT, sequence.stop)
    signal.signal(signal.SIGTERM, sequence.stop)
    try:
        sequence.run()
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        sequence.update(status="failed", error=str(error), finished_at=stamp())
        traceback.print_exc()
        return 1
    finally:
        if lock.exists() and lock.read_text() == str(os.getpid()):
            lock.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
