# Variable-length audio encoders and offline features

CLAP, Dasheng, and BEATs expose variable-length, unprojected token sequences. Both feature modes feed the same trainable width projection, semantic network (Q-Former or BART token encoder), and BART decoder:

- **Online** (`audio_encoder_args.feature_mode: online`, the default): the dataset loads audio, the DataLoader preprocesses it, and the backbone runs during each batch. The older optional `audio_encoder_args.cache_dir` is a lazy cache for a *loaded, frozen* backbone; it does not eliminate backbone construction or preprocessing.
- **Offline** (`feature_mode: offline`): a separate extraction job saves one `[num_tokens, embedding_dim]` tensor per audio and encoder, *before* the trainable projection. The training dataset reads these tensors directly, pads them dynamically, and supplies a Boolean token mask. No pretrained audio backbone or model-specific feature extractor is constructed in this mode. The projection and all downstream modules remain trainable. With `data_args.use_spec: true`, training still reads waveforms to compute the original spectrogram-noise augmentation; validation and testing do not.

| Encoder | Sample rate | Window and valid-token policy | Saved feature layout |
| --- | ---: | --- | --- |
| CLAP (`laion/clap-htsat-unfused`) | 48 kHz | Native 10-second maximum; padded tail contributes only its estimated valid time patches | `[time patches × frequency patches, channels]`, time-major and frequency-minor |
| Dasheng (`mispeech/dasheng-base`) | 16 kHz | Mel frames split at configured `target_length`; valid patch count follows checkpoint patch size and stride | `[time patches, embed_dim]` |
| BEATs (official pretrained `.pt`) | 16 kHz | Full clip by default, or `beats_window_seconds` windows; incomplete time patches are excluded | `[time patches × frequency patches, encoder_embed_dim]`, time-major and frequency-minor |

CLAP's frequency patches are **tokens in the cache**, not folded into its saved embedding dimension. For the existing caption architecture, they are grouped back into one time token immediately before the trainable width projection, preserving the original projection shape and downstream token count. No valid native tokens are pooled, compressed, or arbitrarily truncated in the cache. Ordered window features are concatenated per audio. Cache metadata includes per-window token offsets/counts, valid input units, time/frequency patch counts, patch size where applicable, and flatten order, supporting later frequency pooling or token compression. `audio_args.max_duration_seconds: null` preserves the full clip; a duration cap intentionally caches only that crop. `random_crop: true` is incompatible with reusable offline features.

## Preflight before full extraction

Install the dependencies in [SETUP.md](./SETUP.md) and provide real checkpoint assets. BEATs additionally requires the official `microsoft/unilm/beats` code on `PYTHONPATH` and an official **pretrained**, not classifier-finetuned, checkpoint. The repository does not include audio model weights, the BEATs checkpoint, or audio WAV files. Check each real adapter's token shape and padding before starting a large job:

```bash
python -m unittest discover -s tests
python -m tools.check_audio_encoders --encoder clap
python -m tools.check_audio_encoders --encoder dasheng
PYTHONPATH=/path/to/unilm/beats:$PYTHONPATH python -m tools.check_audio_encoders --encoder beats --beats-checkpoint /path/to/BEATs_iter3.pt
```

Next, extract a few **real** files from each split and inspect the reported token counts, dimensions, errors, and records. `--verify-samples` rereads newly saved tensors and checks exact equality at the chosen storage dtype:

```bash
python -m tools.cache_audio_features --encoder clap --split development --split validation --split evaluation --limit 2 --verify-samples 2 --cache-dir outputs/audio_features
python -m tools.cache_audio_features --encoder dasheng --split development --split validation --split evaluation --limit 2 --verify-samples 2 --cache-dir outputs/audio_features
PYTHONPATH=/path/to/unilm/beats:$PYTHONPATH python -m tools.cache_audio_features --encoder beats --split development --split validation --split evaluation --limit 2 --verify-samples 2 --beats-checkpoint /path/to/BEATs_iter3.pt --cache-dir outputs/audio_features
```

These are checkpoint-specific preflights; fake-backbone unit tests alone cannot establish real pretrained output geometry. A loaded FP32 record should match `AudioEncoderModel.extract_raw` for the same audio, preprocessing, and weights. The built-in `--verify-samples` checks this extraction-to-cache-read round trip. FP16/BF16 storage introduces expected quantization differences.

## Populate the reusable cache

The command below visits all three encoders and all three Clotho splits by default. `--encoder` and `--split` may each be repeated to select smaller jobs. Provide the BEATs checkpoint either on the command line or in the configuration:

```bash
PYTHONPATH=/path/to/unilm/beats:$PYTHONPATH python -m tools.cache_audio_features --cache-dir outputs/audio_features --beats-checkpoint /path/to/BEATs_iter3.pt --device cuda --batch-size 8 --num-workers 4 --storage-dtype fp32
```

The layout is `<cache-dir>/<encoder>/<development|validation|evaluation>/<hash-prefix>/<audio-path-hash>.pt`. Each audio path is visited once per split despite Clotho's five captions per clip. On restart, valid records are skipped **before audio decoding**. Temporary files and atomic replacement protect completed records. Progress, elapsed time, errors, token-count min/median/p95/max, embedding dimensions, and file-size statistics are printed for each job; a nonzero exit signals failed files. `fp32` is the default storage precision; `fp16` and `bf16` are available. `--overwrite` recomputes matching files.

Records identify the source by resolved path, size, and modification time, and store the extraction configuration fingerprint, backbone-weight digest, preprocessing fingerprint, tensor, and patch/window metadata. Offline loading checks the source and configuration identity without loading the backbone. A changed BEATs checkpoint size or modification time invalidates its cache; a mutable Hugging Face revision changing in place cannot be detected without loading its weights, so use `--overwrite` and prefer immutable revisions.

## Train and validate from cached features

Set `audio_encoder_args.feature_mode: offline` and `audio_encoder_args.offline_cache_root` in [settings.yaml](./settings/settings.yaml), or use CLI overrides. Encoder, model ID/revision, BEATs checkpoint path, sample rate, window policy, and duration cap must match extraction. Missing or stale files fail loudly instead of silently encoding online. The current training dataset combines **development and validation** audio; its validation and test loaders both use **evaluation** audio, preserving existing split logic. Cache all three splits for full training and validation.

```bash
python lightningTrain.py --mode train --encoder clap --feature-mode offline --offline-cache-root outputs/audio_features --smoke
python lightningTrain.py --mode train --encoder dasheng --feature-mode offline --offline-cache-root outputs/audio_features --smoke
python lightningTrain.py --mode train --encoder beats --beats-checkpoint /path/to/BEATs_iter3.pt --feature-mode offline --offline-cache-root outputs/audio_features --smoke
```

In offline mode, `--smoke` selects two cached audio files per split and runs one training batch plus one validation batch, including caption generation. It skips the full SPIDEr metric calculation, which is not needed to verify the pipeline. Run all three on actual data and checkpoints before a full experiment; remove `--smoke` for full training. `--mode validate` requires `--checkpoint` or `--init-weights` as in the online pipeline. `audio_encoder_args.freeze: false` cannot use offline mode, because backbone fine-tuning needs live forwards. `token_encoder_args.max_position_embeddings` still limits the BART-style semantic encoder; an overlong sequence raises an error rather than discarding tokens.

The previous fixed 94-token interface is not used. CLAP's saved native patch-token layout is unfolded only for caching; the caption model retains its historical frequency-folded trainable projection. `--init-weights` warm-starts only compatible non-encoder tensors; use a same-architecture checkpoint to resume a full run.

## Frontend padding limits

The [CLAP frontend](https://huggingface.co/laion/clap-htsat-unfused/blob/main/preprocessor_config.json) has a fixed 10-second input and no audio attention mask in [ClapAudioModel](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/clap/modeling_clap.py). Its final short window is zero-padded. The adapter removes estimated invalid output time patches, but CLAP can still mix padded context into valid features internally. [Dasheng](https://huggingface.co/mispeech/dasheng-base/blob/main/modeling_dasheng.py) also has no attention-mask argument, so its final native window can mix padding into valid hidden states before invalid tail tokens are removed. [BEATs](https://github.com/microsoft/unilm/blob/master/beats/BEATs.py) receives a patch-level transformer mask derived from true fbank frame counts and checkpoint patch size. These are properties of the original frontends, not additional offline-cache compression.
