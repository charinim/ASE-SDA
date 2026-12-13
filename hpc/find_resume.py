"""Print the last checkpoint of an unfinished run with this exp_name, if there is one.

A run is unfinished when it has checkpoints/last.ckpt but no checkpoints/selection.json
(selection.json is only written once training and checkpoint selection are done).
If several unfinished runs share the name, the newest one wins. Prints nothing when
there is nothing to resume, so the sbatch script starts a fresh run instead.

    uv run --no-sync python hpc/find_resume.py --exp-name qformer_dasheng_k32_seed42
"""
import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = PROJECT_ROOT / "outputs" / "experiments"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-name", required=True)
    args = parser.parse_args()

    candidates = []
    for metadata_path in EXPERIMENTS.glob("*/metadata.json"):
        experiment = metadata_path.parent
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        last = experiment / "checkpoints" / "last.ckpt"
        finished = (experiment / "checkpoints" / "selection.json").is_file()
        if metadata.get("exp_name") == args.exp_name and last.is_file() and not finished:
            candidates.append((metadata.get("created_at", ""), last))

    if candidates:
        print(max(candidates)[1])


if __name__ == "__main__":
    main()
