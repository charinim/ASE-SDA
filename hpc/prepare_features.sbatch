#!/bin/bash
# Phase 0: download and check resources, then build the offline feature caches
# for all 3 encoders x 3 Clotho splits. Run this once before the sweep.
# Submit from the ASE-SDA folder: sbatch hpc/prepare_features.sbatch (add --account if required).
#SBATCH --job-name=asesda-features
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.out
#SBATCH --account=torch_pr_1469_general

set -euo pipefail
# uv installs into ~/.local/bin, which batch jobs don't always have on PATH.
export PATH="$HOME/.local/bin:$PATH"
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi || true
cd "$SLURM_SUBMIT_DIR"

CACHE_DIR=outputs/audio_features

# Clotho, encoder weights, Java 11 and the SPICE jars (skips what is already there).
uv run --locked --no-sync -m tools.setup_resources
uv run --locked --no-sync -m tools.setup_resources --check

# One encoder at a time: SETUP.md says the all-encoder call keeps every
# backbone in GPU memory, so this is the safer option.
for encoder in clap dasheng beats; do
    echo "=== Extracting $encoder features at $(date)"
    uv run --locked --no-sync -m tools.cache_audio_features \
        --cache-dir "$CACHE_DIR" --storage-dtype fp32 --encoder "$encoder"
done

uv run --locked --no-sync -m tools.cache_audio_features \
    --cache-dir "$CACHE_DIR" --storage-dtype fp32 --check --check-crc

echo "Finished at $(date)"
