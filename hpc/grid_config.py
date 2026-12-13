"""Write the config for one run of the Q-Former sweep.

We start from settings/settings.yaml and only change the things we sweep
(audio encoder, number of query tokens, seed), plus the experiment name and
offline feature mode. Every other line is copied as is, so all runs share the
same learning rates, schedule, mixup and spectrogram noise.

We edit the lines as text instead of loading and re-dumping the YAML, because
re-dumping drops the !!float tags (4e-6 would turn into a string for PyYAML)
and the comments.

Example:
    uv run --no-sync python hpc/grid_config.py --encoder dasheng --num-queries 32 --seed 42
It prints the path of the YAML it wrote, which the sbatch script passes to
lightningTrain.py --config.
"""
import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.experiments import read_config  # same YAML reader as lightningTrain.py


def set_value(text, key, value, indent):
    """Replace the value of `key` at the given indentation, keeping any trailing comment."""
    pattern = re.compile(rf"^({' ' * indent}{key}:[ \t]*)[^#\n]*?([ \t]*#.*)?$", re.MULTILINE)
    new_text, count = pattern.subn(lambda m: f"{m.group(1)}{value}{m.group(2) or ''}", text)
    if count != 1:
        raise SystemExit(f"Expected exactly one '{key}:' line at indent {indent}, found {count}.")
    return new_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", required=True, choices=("clap", "dasheng", "beats"))
    parser.add_argument("--num-queries", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--base", default=PROJECT_ROOT / "settings" / "settings.yaml", type=Path)
    parser.add_argument("--out-dir", default=PROJECT_ROOT / "outputs" / "grid_configs", type=Path)
    args = parser.parse_args()
    if args.num_queries <= 0:
        parser.error("--num-queries must be positive (the Q-Former needs at least one query)")

    base = read_config(args.base)
    if base["token_encoder_args"]["type"] != "qformer":
        raise SystemExit("settings.yaml has token_encoder_args.type != qformer; the sweep is for the Q-Former.")
    if base["audio_encoder_args"].get("model_name"):
        # A fixed model_name would override the encoder we pick here.
        raise SystemExit("Set audio_encoder_args.model_name to null so each encoder uses its pinned model.")

    name = f"qformer_{args.encoder}_k{args.num_queries}_seed{args.seed}"
    text = args.base.read_text(encoding="utf-8")
    text = set_value(text, "exp_name", f"'{name}'", indent=0)
    text = set_value(text, "seed", args.seed, indent=0)
    text = set_value(text, "model_arch", f'"{args.encoder}"', indent=2)
    text = set_value(text, "feature_mode", "offline", indent=2)
    text = set_value(text, "num_query_tokens", args.num_queries, indent=2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"{name}.yaml"
    path.write_text(text, encoding="utf-8")

    # Read it back to make sure the edit did what we wanted.
    written = read_config(path)
    assert written["exp_name"] == name and written["seed"] == args.seed
    assert written["audio_encoder_args"]["model_arch"] == args.encoder
    assert written["audio_encoder_args"]["feature_mode"] == "offline"
    assert written["token_encoder_args"]["num_query_tokens"] == args.num_queries
    print(path)


if __name__ == "__main__":
    main()
