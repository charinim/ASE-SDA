#!/bin/bash
# Q-Former sweep: 3 encoders x 3 query counts = 9 runs, one per array task.
#
#   task  encoder  K        task  encoder  K        task  encoder  K
#    0    clap     8         3    dasheng  8         6    beats    8
#    1    clap     32        4    dasheng  32        7    beats    32
#    2    clap     64        5    dasheng  64        8    beats    64
#
# Each task trains on Clotho development, picks the beam size and checkpoint by
# validation SPIDEr, then scores the evaluation split (all inside lightningTrain.py).
# Everything else comes from settings/settings.yaml. See hpc/TRAINING_PLAN.md.
#
# Full grid (seed 42):       sbatch hpc/train_grid.sbatch
# Pilot (dasheng, K=32):     sbatch --array=4 --time=04:00:00 --export=ALL,EPOCHS=5 hpc/train_grid.sbatch
# Extra seeds for K=32:      sbatch --array=1,4,7 --export=ALL,SEED=1 hpc/train_grid.sbatch
# Add --account/--partition on the command line if your cluster needs them.
#SBATCH --job-name=asesda-grid
#SBATCH --array=0-8
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=%x_%A_%a.out
#SBATCH --account=torch_pr_1469_general

set -euo pipefail
# uv installs into ~/.local/bin, which batch jobs don't always have on PATH.
export PATH="$HOME/.local/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"

ENCODERS=(clap dasheng beats)
QUERY_COUNTS=(8 32 64)
SEED=${SEED:-42}
EPOCHS=${EPOCHS:-}   # empty = use training.epochs from settings.yaml

task=${SLURM_ARRAY_TASK_ID:?submit this script as an array job}
if (( task < 0 || task > 8 )); then
    echo "Array index $task is outside 0-8" >&2
    exit 1
fi
encoder=${ENCODERS[task / 3]}
k=${QUERY_COUNTS[task % 3]}

echo "Job $SLURM_JOB_ID task $task on $(hostname) at $(date)"
echo "encoder=$encoder K=$k seed=$SEED epochs=${EPOCHS:-from settings}"
nvidia-smi || true

config=$(uv run --locked --no-sync python hpc/grid_config.py \
    --encoder "$encoder" --num-queries "$k" --seed "$SEED")
echo "Config: $config"

extra=()
if [[ -n "$EPOCHS" ]]; then
    extra+=(--epochs "$EPOCHS")
fi

uv run --locked --no-sync lightningTrain.py --mode train \
    --config "$config" --feature-mode offline \
    --num-workers "${SLURM_CPUS_PER_TASK:-8}" ${extra[@]+"${extra[@]}"}

echo "Finished at $(date)"
