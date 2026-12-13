#!/bin/bash
# Q-Former sweep with several runs sharing one GPU.
#
# Why: one run alone keeps the GPU only ~50% busy (batches are small and the
# caption scoring after each epoch runs on the CPU). NYU HPC cancels GPU jobs
# under 50% utilization, so we pack the runs of one encoder onto one GPU.
# Each run is still a normal, independent run with the settings.yaml config;
# packing changes speed, not results.
#
#   task 0 = clap, task 1 = dasheng, task 2 = beats
#   each task runs every (K, seed) pair from KS x SEEDS at the same time
#
# Grid (3 GPUs, 3 runs each):   sbatch hpc/train_grid_packed.sbatch
# Seeds for the best K (e.g. 32), 2 runs per GPU:
#                               sbatch --export=ALL,KS=32,SEEDS="1 2" hpc/train_grid_packed.sbatch
#
# Runs that were cancelled or timed out resume from their last.ckpt automatically
# (see hpc/find_resume.py), so after a timeout just submit the same command again.
# Make sure the old copy of a run isn't still running before you resubmit it.
#SBATCH --job-name=asesda-packed
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=%x_%A_%a.out
#SBATCH --account=torch_pr_1469_general

set -uo pipefail   # no -e: one failed run shouldn't kill the other runs on the GPU
# uv installs into ~/.local/bin, which batch jobs don't always have on PATH.
export PATH="$HOME/.local/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"

ENCODERS=(clap dasheng beats)
read -r -a ks <<< "${KS:-8 32 64}"
read -r -a seeds <<< "${SEEDS:-42}"

task=${SLURM_ARRAY_TASK_ID:?submit this script as an array job}
if (( task < 0 || task > 2 )); then
    echo "Array index $task is outside 0-2" >&2
    exit 1
fi
encoder=${ENCODERS[task]}
n_runs=$(( ${#ks[@]} * ${#seeds[@]} ))
# Split the CPUs between runs, keeping ~2 per run for Java scoring and the main process.
workers=$(( ${SLURM_CPUS_PER_TASK:-16} / n_runs - 2 ))
(( workers < 1 )) && workers=1

echo "Job $SLURM_JOB_ID task $task on $(hostname) at $(date)"
echo "encoder=$encoder K=(${ks[*]}) seeds=(${seeds[*]}) runs=$n_runs workers/run=$workers"
nvidia-smi || true

pids=()
names=()
for seed in "${seeds[@]}"; do
    for k in "${ks[@]}"; do
        name="qformer_${encoder}_k${k}_seed${seed}"
        log="${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${name}.log"
        resume=$(uv run --locked --no-sync python hpc/find_resume.py --exp-name "$name")
        if [[ -n "$resume" ]]; then
            echo "$name: resuming from $resume (log: $log)"
            # A resumed run reads its own saved config, so no --config here.
            cmd=(lightningTrain.py --mode train --feature-mode offline --checkpoint "$resume")
        else
            config=$(uv run --locked --no-sync python hpc/grid_config.py \
                --encoder "$encoder" --num-queries "$k" --seed "$seed")
            echo "$name: new run with $config (log: $log)"
            cmd=(lightningTrain.py --mode train --feature-mode offline --config "$config")
        fi
        uv run --locked --no-sync "${cmd[@]}" --num-workers "$workers" > "$log" 2>&1 &
        pids+=($!)
        names+=("$name")
        sleep 30   # stagger start-up so the runs don't all validate at the same moment
    done
done

status=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        echo "${names[$i]}: finished OK at $(date)"
    else
        echo "${names[$i]}: FAILED (exit $?), see its .log file" >&2
        status=1
    fi
done
echo "All runs done at $(date)"
exit $status
