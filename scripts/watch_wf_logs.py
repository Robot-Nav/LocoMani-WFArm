"""Follow the active WF sequence log across training and evaluation blocks."""

import argparse
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lines", type=int, default=60, help="Initial tail lines on each log switch")
    parser.add_argument("--once", action="store_true", help="Print one snapshot and exit")
    parser.add_argument('--legacy',action='store_true',help='Show the original flat/speed sequence instead of workspace training')
    parser.add_argument('--workflow',choices=['base','supervised','workspace','locomotion','arm','whole','observer','velocity-data','teacher','student','bank','mild','legacy'],help='Choose a specific training workflow')
    args = parser.parse_args()
    if args.lines < 1:
        parser.error("--lines must be positive")
    status_path = ROOT / "logs/wf_training_sequence/latest_status.json"
    workspace=ROOT/'logs/wf_arm_workspace/latest_status.json'
    if workspace.exists() and not args.legacy:status_path=workspace
    locomotion=ROOT/'logs/wf_locomotion/latest_status.json'
    if locomotion.exists() and not args.legacy:status_path=locomotion
    supervised=ROOT/'logs/wf_supervised/latest_status.json'
    if supervised.exists() and not args.legacy:status_path=supervised
    if args.workflow:
        folder={'base':'wf_base_recovery','supervised':'wf_supervised','workspace':'wf_arm_workspace','locomotion':'wf_locomotion','arm':'wf_piper_x_workspace','whole':'wf_whole_robot','observer':'wf_velocity_candidate','velocity-data':'wf_velocity_estimator','teacher':'wf_privileged_teacher','student':'wf_distillation','bank':'wf_arm_bank_refinement','mild':'wf_mild_terrain','legacy':'wf_training_sequence'}[args.workflow]
        if args.workflow=='arm' and (ROOT/'logs/wf_piper_x_workspace_refined/latest_status.json').exists():
            folder='wf_piper_x_workspace_refined'
        if args.workflow in ['arm','bank']:
            candidates=[ROOT/'logs'/name/'latest_status.json' for name in
                ['wf_arm_bank_refinement','wf_full_bank_refinement','wf_hard_bank_refinement','wf_joint_ik_refinement','wf_arm_branch_refinement','wf_residual_arm','wf_joint_goal_arm']]
            candidates=[path for path in candidates if path.exists()]
            if candidates:folder=max(candidates,key=lambda path:path.stat().st_mtime).parent.name
        status_path=ROOT/'logs'/folder/('status.json' if args.workflow in ['mild','base'] else 'latest_status.json')
    current = None
    position = 0
    waiting = False
    try:
        while True:
            try:
                status = json.loads(status_path.read_text())
                if args.workflow=='base' and status.get('pilot_status'):
                    status=json.loads(Path(status['pilot_status']).read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                if not waiting:
                    print(f"Waiting for {status_path}", flush=True)
                    waiting = True
                if args.once:
                    return 1
                time.sleep(.5)
                continue
            waiting = False
            log_path=status.get('current_log') or status.get('log')
            path = Path(log_path) if log_path else None
            if path and path.is_file():
                switched = path != current
                if switched:
                    current, position = path, 0
                    route=f" / route={status['training_route']}" if status.get('training_route') else ''
                    print(f"\n[{status.get('updated_at')}] {status.get('current_stage')} / {status.get('activity')} / device={status.get('training_device','cuda:0')}{route}\n{path}", flush=True)
                with path.open("rb") as file:
                    size = path.stat().st_size
                    if switched or size < position:
                        start = max(0, size - 131072)
                        file.seek(start)
                        if start:
                            file.readline()
                        output = b"".join(file.read().splitlines(keepends=True)[-args.lines:])
                    else:
                        file.seek(position)
                        output = file.read()
                    position = file.tell()
                if output:
                    print(output.decode(errors="replace"), end="", flush=True)
            terminal = status.get("status") in ("complete", "failed", "interrupted",'awaiting_gpu_validation','superseded','checkpoint_ready',
                'pilot_evaluated_pending_rough_sim2sim','pilot_rejected_needs_refinement','candidate_passed_nominal_pending_joint','component_validated_pending_joint',
                'data_ready','candidate_needs_refinement','nominal_candidate_pending_full_workspace',
                'stopped_for_strategy_review','component_failed_requires_review','component_passed_requires_larger_audit')
            if terminal:
                print(f"\nWorkflow {status['status']}: {status.get('error', '')}", flush=True)
                if status['status']=='awaiting_gpu_validation':
                    print('CPU checks passed. GPU validation remains pending; the default deployment model has not been replaced.',flush=True)
                if status['status'] in ('data_ready','candidate_needs_refinement','nominal_candidate_pending_full_workspace'):
                    print('Auxiliary work finished; full whole-robot acceptance is still required.',flush=True)
            if args.once or terminal:
                return 1 if status.get("status") == "failed" else 0
            time.sleep(.5)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
