#!/bin/bash
# Approach 3: Interactive Compute Node as Coordinator
#
# Gets an interactive compute node in a container.  The coordinator runs
# locally on that node (CPU-only) and submits sbatch jobs for remote workers
# via launcher: slurm.  All the slurm_env complexity is avoided.
#
# 1 GPU is always allocated (required by the interactive partition).
# A GPU keeper process runs in the background to prevent the scheduler from
# reclaiming the allocation due to GPU under-utilisation.
# All actual compute (trainer, generator) runs on remote sbatch nodes defined
# in the YAML config — nothing heavy runs on the coordinator.
#
# Usage:
#   ./interactive_slurm_coordinator.sh [CONFIG]
#
#   CONFIG  Optional YAML config to run directly (non-interactive).
#           If omitted, drops into an interactive bash shell.
#
# Examples:
#   ./interactive_slurm_coordinator.sh
#       → interactive shell; run python -m apps.grpo.main manually
#   ./interactive_slurm_coordinator.sh apps/grpo/interactive_qwen3_1.7b_slurm.yaml
#       → runs that config directly, no shell
#   ./interactive_slurm_coordinator.sh apps/grpo/qwen3_1.7b_4node_slurm.yaml
#       → 4-node run directly

set -euo pipefail

ACCOUNT="coreai_dlalgo_nemorl"
CONFIG="${1:-}"          # optional: path to YAML config to run directly (non-interactive)
TIME_LIMIT="4:00:00"
PARTITION="batch"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="/lustre/fs1/portfolios/coreai/projects/coreai_dlalgo_nemorl/users/zhiyul/benchmark-rl/torchforge"
CONTAINER_PATH="/lustre/fs1/portfolios/coreai/users/zhiyul/containers/torchforge_grpo_v1.0_flash.sqsh"

# ── Slurm auth mounts ──────────────────────────────────────────────────────────
# sbatch inside the container needs munge for authentication.
MUNGE_LIB=$(ldconfig -p 2>/dev/null | awk '/libmunge\.so\.2/{print $NF}' | head -1)
if [ -z "${MUNGE_LIB:-}" ]; then
    for p in /usr/lib64/libmunge.so.2 /usr/lib/x86_64-linux-gnu/libmunge.so.2; do
        [ -f "$p" ] && MUNGE_LIB="$p" && break
    done
fi
echo "libmunge.so.2: ${MUNGE_LIB:-NOT FOUND}"

MOUNTS="/lustre:/lustre,${REPO_DIR}:${REPO_DIR}"
MOUNTS="${MOUNTS},/cm/shared/apps/slurm:/cm/shared/apps/slurm"
MOUNTS="${MOUNTS},/etc/passwd:/etc/passwd:ro,/etc/group:/etc/group:ro"
[ -n "${MUNGE_LIB:-}" ] && MOUNTS="${MOUNTS},${MUNGE_LIB}:${MUNGE_LIB}:ro"
[ -d "/run/munge" ]      && MOUNTS="${MOUNTS},/run/munge:/run/munge:ro"

# ── RC file (sourced by bash on entry) ────────────────────────────────────────
RC_FILE="${SCRIPT_DIR}/.grpo_coordinator_rc_$$.sh"

cat > "${RC_FILE}" << 'RC_EOF'
# ── TorchForge Python environment ─────────────────────────────────────────────
[ -f /etc/profile.d/torchforge.sh ] && source /etc/profile.d/torchforge.sh

# ── Slurm binaries (coordinator needs sbatch to submit worker jobs) ────────────
export PATH="/cm/shared/apps/slurm/current/bin:$PATH"

# ── Secrets (HF_TOKEN, WANDB_API_KEY, …) ──────────────────────────────────────
[ -f /lustre/fsw/portfolios/coreai/users/zhiyul/secrets.sh ] && \
    source /lustre/fsw/portfolios/coreai/users/zhiyul/secrets.sh

# ── Standard env vars ─────────────────────────────────────────────────────────
export HF_HOME=/lustre/fsw/portfolios/coreai/users/zhiyul/hf_cache
export XDG_RUNTIME_DIR=/tmp/runtime-$(id -u)
mkdir -p "$XDG_RUNTIME_DIR"

# Extend Monarch/vLLM timeouts to cover: sbatch queue + enroot container start
# + Python worker startup + vLLM model load (easily 5-10 min on cold container)
export HYPERACTOR_MESSAGE_DELIVERY_TIMEOUT_SECS=600

# ── GPU keeper with watchdog ───────────────────────────────────────────────────
# Background watchdog that spawns a GPU matmul worker and restarts it if it
# dies for any reason (OOM, signal, CUDA error, etc.).  Checked every 30s.
_gpu_keeper_worker() {
    python -c "
import torch, signal, sys
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
if not torch.cuda.is_available():
    raise SystemExit(0)
dev = torch.device('cuda')
a = torch.randn(4096, 4096, device=dev)
b = torch.randn(4096, 4096, device=dev)
print('[gpu-keeper] started on', torch.cuda.get_device_name(0), flush=True)
while True:
    torch.mm(a, b)
    torch.cuda.synchronize()
"
}

GPU_KEEPER_LOG="${REPO_DIR}/gpu_keeper_$(date +%Y%m%d_%H%M%S).log"
(
    echo "[$(date)] GPU keeper watchdog started (PID $$)" >> "$GPU_KEEPER_LOG"
    restart_count=0
    while true; do
        restart_count=$((restart_count + 1))
        echo "[$(date)] Starting GPU keeper (attempt #${restart_count})" >> "$GPU_KEEPER_LOG"
        _gpu_keeper_worker >> "$GPU_KEEPER_LOG" 2>&1
        exit_code=$?
        echo "[$(date)] GPU keeper died (exit=${exit_code}, attempt #${restart_count}), restarting in 5s..." >> "$GPU_KEEPER_LOG"
        sleep 5
    done
) &
disown
echo "GPU keeper watchdog running in background (log: $GPU_KEEPER_LOG)"

# ── Ready banner ───────────────────────────────────────────────────────────────
echo "================================================"
echo "Coordinator node : $(hostname)"
echo "Python           : $(which python 2>/dev/null || echo NOT FOUND)"
if which sbatch &>/dev/null; then
    echo "sbatch           : $(which sbatch)"
else
    echo "WARNING: sbatch not found — cannot submit worker jobs!"
fi
echo "CUDA GPUs        : $(python -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo unknown)"
echo ""
echo "Run training:"
echo "  python -m apps.grpo.main --config apps/grpo/interactive_qwen3_1.7b_slurm.yaml"
echo "  python -m apps.grpo.main --config apps/grpo/qwen3_1.7b_4node_slurm.yaml"
echo ""
echo "Your config must have:  provisioner.launcher: slurm"
echo "================================================"
RC_EOF

# Clean up RC file when this script exits
trap "rm -f '${RC_FILE}'" EXIT

# ── Info ───────────────────────────────────────────────────────────────────────
echo "================================================"
echo "Approach 3: Interactive Compute Node as Coordinator"
echo "Coordinator (this node) submits sbatch for workers"
echo "------------------------------------------------"
echo "Account:    ${ACCOUNT}"
echo "Partition:  ${PARTITION}"
echo "Alloc GPUs: 1  (partition minimum; GPU keeper keeps it warm)"
echo "Time limit: ${TIME_LIMIT}"
echo "Container:  $(basename "${CONTAINER_PATH}")"
echo "Config:     ${CONFIG:-<interactive shell>}"
echo "================================================"
echo ""

# ── Launch ─────────────────────────────────────────────────────────────────────
# Use salloc (holds the allocation) + srun (runs inside it).
# Ctrl+C kills the srun step but the allocation stays alive so you can re-run.
SRUN_CMD=(
    /cm/shared/apps/slurm/current/bin/srun -N1 -n1
    --overlap
    --export=ALL
    --no-container-mount-home
    --container-image="${CONTAINER_PATH}"
    --container-mounts="${MOUNTS}"
    --container-workdir="${REPO_DIR}"
    --pty bash -c
)

if [ -n "${CONFIG}" ]; then
    INNER="source '${RC_FILE}'; python -m apps.grpo.main --config '${CONFIG}'"
else
    INNER="source '${RC_FILE}'; exec bash"
fi

/cm/shared/apps/slurm/current/bin/salloc -N1 \
    -A "${ACCOUNT}" \
    -p "${PARTITION}" \
    -J grpo-coordinator \
    -t "${TIME_LIMIT}" \
    --gres="gpu:1" \
    --cpus-per-task=32 \
    --mem=200G \
    bash -c "
echo 'Allocation \$SLURM_JOB_ID ready on \$(hostname). Ctrl+C kills the step, not the allocation.'
echo 'Re-run with: srun --overlap --jobid=\$SLURM_JOB_ID --pty ...'
echo ''
${SRUN_CMD[*]} \"${INNER}\"
echo ''
echo 'Step exited. Allocation \$SLURM_JOB_ID is still alive.'
echo 'Drop into a new shell, or exit to release the allocation.'
exec bash
"

# echo "================================================"
# source /lustre/fs1/portfolios/coreai/users/zhiyul/secrets.sh
# export HF_HOME=/lustre/fsw/portfolios/coreai/users/zhiyul/hf_cache