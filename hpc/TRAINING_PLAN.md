# Q-Former training plan (HPC)

## Goal

We want to know whether replacing ASE-SDA's self-attention semantic encoder with a BLIP-2 style
Q-Former (learned queries that cross-attend to the audio tokens) improves Clotho captioning.
We sweep two things: the **audio encoder** and the **number of query tokens K**. We compare against
the numbers published in the ASE-SDA paper; we don't retrain the baseline.

## What stays fixed (from `settings/settings.yaml`)

| Setting | Value |
|---|---|
| Data | Clotho only: train on development, select on validation, test on evaluation |
| Token encoder | Q-Former, 2 layers, decoder sees `[queries ; audio tokens]` |
| Paper ingredients | mixup on, spectrogram noise on (`freq_as_tokens`) |
| Decoder | BART-base config, trained from scratch, label smoothing 0.2 |
| Optimizer | AdamW, lr 4e-6 (decoder + adapter), qformer_lr 1e-4, weight decay 1e-6 |
| Schedule | 2 warm-up epochs from 1/3 of the LR, then cosine to 0 over 100 epochs |
| Training | batch 8, gradient clipping 2.0, early stopping after 10 epochs without val SPIDEr gain |
| Selection | beam size (2/3/4) and checkpoint picked by validation SPIDEr |
| Features | offline caches in `outputs/audio_features` (audio encoders are frozen anyway) |

## What we sweep

| | K = 8 | K = 32 | K = 64 |
|---|---|---|---|
| CLAP | task 0 | task 1 | task 2 |
| Dasheng | task 3 | task 4 | task 5 |
| BEATs | task 6 | task 7 | task 8 |

9 runs with seed 42, then 2 extra seeds (1, 2) for the best K on all three encoders = **15 runs**.
`hpc/grid_config.py` makes each run's config from `settings.yaml`, changing only the encoder, K,
the seed, the name and `feature_mode: offline`. The config is saved under `outputs/grid_configs/`
and again in the experiment folder.

## Steps

Run everything from the ASE-SDA folder on the cluster, after `uv sync --locked --python 3.12`.
Add `--account` / `--partition` to `sbatch` if the cluster needs them.

**0. Check the queue and the pipeline** (minutes)
```bash
sbatch hpc/test_queue.sbatch
sbatch hpc/smoke_test.sbatch
```

**1. Resources and offline features** (once, ~a few hours, 1 GPU)
```bash
sbatch hpc/prepare_features.sbatch
```
Downloads Clotho, the encoder weights, Java 11 and the SPICE jars. Then builds and CRC-checks the
3 encoders × 3 splits feature archives.

**2. Pilot: one real run, 5 epochs, full scoring** (a few hours)
```bash
sbatch --array=4 --time=04:00:00 --export=ALL,EPOCHS=5 hpc/train_grid.sbatch   # Dasheng, K=32
```
No full-corpus scored run of this pipeline has been done yet, so this is the first real check. Look at:
- minutes per training epoch and per validation epoch (3 beam sizes + SPICE), from the `.out` log.
  Multiply by ~40–100 epochs to set `--time` for the grid.
- peak memory: `sacct -j <jobid> --format=JobID,MaxRSS,Elapsed`. SPICE alone asks Java for 8 GB.
- `val_spider` going up over the 5 epochs and captions in
  `outputs/experiments/<id>/validation/.../val_captions_epochNN.csv` that aren't all the same.
- that `outputs/experiments/<id>/evaluation/<run>/csv/metrics.csv` has `eval_*` values at the end.

**Decision after the pilot (learning rate).** The decoder is trained from scratch at lr 4e-6. That's
about 10× lower than the paper's 3e-5. If val SPIDEr barely moves in the pilot, raise `optim_args.lr`
in `settings.yaml` (e.g. 3e-5), re-run the pilot, and only then start the grid. The LR must be the
same for all 15 runs.

**3. Grid: 3 runs per GPU** (3 GPUs, one per encoder)
```bash
sbatch hpc/train_grid_packed.sbatch
```
One run alone only keeps the GPU ~50% busy: batches are small and caption scoring after each
epoch runs on the CPU. NYU HPC cancels GPU jobs that stay under 50% utilization for 2 hours, and
our first 9-GPU grid was cancelled for that reason. The packed script runs K = 8, 32 and 64 of
one encoder together on one GPU, with one `.log` file per run. Each run is still an independent
run with the same config, so packing changes speed, not results.

If a job times out or gets cancelled, submit the same command again. Every unfinished run (it has
`last.ckpt` but no `selection.json`) resumes from its last checkpoint (`hpc/find_resume.py`).
Make sure no old copy of a run is still running when you resubmit.

**4. Seeds for the best K** (pick K by mean validation SPIDEr over the 3 encoders, not test SPIDEr)
```bash
# example if K=32 wins: 2 runs (seeds 1 and 2) per encoder GPU
sbatch --export=ALL,KS=32,SEEDS="1 2" hpc/train_grid_packed.sbatch
```

**5. Collect results**
```bash
uv run --no-sync python hpc/collect_results.py
```
Writes `outputs/grid_results.csv` (one row per run: test BLEU-1/4, METEOR, ROUGE-L, CIDEr, SPICE,
SPIDEr, val SPIDEr, chosen beam) and prints the mean ± std over seeds for each (encoder, K).
Runs with a different epoch budget, such as the 5-epoch pilot, are listed but left out of the summary.

## If a job dies

Runs time out or get pre-empted. Resume from the last checkpoint with the same config:
```bash
uv run --locked --no-sync lightningTrain.py --mode train --feature-mode offline \
    --checkpoint outputs/experiments/<ID>/checkpoints/last.ckpt
```
Re-score a finished run on the evaluation split:
```bash
uv run --locked --no-sync lightningTrain.py --mode evaluate \
    --checkpoint outputs/experiments/<ID>/checkpoints/<SELECTED>.ckpt   # from selection.json
```

## Reporting against the paper

- Report **test (evaluation split)** METEOR, CIDEr, SPICE and SPIDEr. Our code doesn't compute SPIDEr-FL, so leave that column out.
- Compare only with the paper's **Clotho-only** rows. Write in the report that the paper also trained
  on the validation split, while we keep it for selection. Our training set is ~20% smaller.
- Report the 3-seed mean ± std for the best K. The rest of the grid is single-seed, so differences
  smaller than the seed std aren't meaningful.
- Use validation SPIDEr for every choice (K, LR, beam size). Look at the test numbers only at the end.

## Optional follow-ups (need small code changes)

- **No-query control** (decoder sees audio tokens only, no Q-Former). It shows how much the queries
  themselves add. The current code needs K ≥ 1, so this needs a flag.
- `use_audio_tokens: false` (queries only) for the best encoder/K: shows if the queries alone carry
  enough information. This one already works through settings.yaml.
