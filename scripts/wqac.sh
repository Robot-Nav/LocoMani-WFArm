#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/.."
if [[ "${1:-}" != "v1" || ! "${2:-}" =~ ^(train|evaluate)$ ]]; then
    echo "Usage: bash scripts/wqac.sh v1 train|evaluate [options]"
    exit 2
fi
module="wqac.v1.$2"
backend=mujoco
if [[ "$2" == train ]]; then backend=isaac; fi
shift 2
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin="${WQAC_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    python_bin="$(command -v python)"
fi
args=()
while (( $# )); do
    case "$1" in
        --backend) backend="${2:?missing backend}"; shift 2 ;;
        --backend=*) backend="${1#*=}"; shift ;;
        --help|-h) exec "$python_bin" -m "$module" --help ;;
        *) args+=("$1"); shift ;;
    esac
done
if [[ "$backend" == isaac ]]; then
    sim_root="${WF_ISAAC_ROOT:-$HOME/isaacsim}"
    lab_root="${WF_ISAACLAB_ROOT:-$HOME/IsaacLab}"
    # The upstream Kit script reads some optional variables before setting them.
    set +u
    source "$sim_root/setup_conda_env.sh"
    set -u
    export PYTHONPATH="$lab_root/source/isaaclab:$lab_root/source/isaaclab_assets:$lab_root/source/isaaclab_tasks:$lab_root/source/isaaclab_rl:$PYTHONPATH"
    unset DISPLAY WAYLAND_DISPLAY
    if [[ -z "${VK_DRIVER_FILES:-}${VK_ICD_FILENAMES:-}" ]]; then
        for manifest in /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json; do
            if [[ -r "$manifest" ]]; then
                export VK_DRIVER_FILES="$manifest" VK_ICD_FILENAMES="$manifest"
                break
            fi
        done
    fi
fi
exec "$python_bin" -B -m "$module" --backend "$backend" "${args[@]}"
