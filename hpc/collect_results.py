"""Gather the held-out (evaluation split) scores of every sweep run into one table.

For each experiment under outputs/experiments/ we read:
  - metadata.json / config.yaml  -> encoder, number of queries, seed
  - checkpoints/selection.json   -> validation SPIDEr of the chosen checkpoint
  - evaluation/<run>/csv/metrics.csv -> eval_* metrics on the Clotho evaluation split

Writes outputs/grid_results.csv (one row per run) and prints a summary with the
mean and std over seeds for each (encoder, K).

    uv run --no-sync python hpc/collect_results.py
"""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from ruamel.yaml import YAML

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = PROJECT_ROOT / "outputs" / "experiments"
METRICS = ["bleu_1", "bleu_4", "meteor", "rouge_l", "cider", "spice", "spider"]


def last_eval_row(metrics_csv):
    """CSVLogger writes one row per log call; keep the last row that has eval_spider."""
    with metrics_csv.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("eval_spider")]
    return rows[-1] if rows else None


def collect():
    yaml = YAML(typ="safe", pure=True)
    # Runs with a different epoch budget (e.g. the 5-epoch pilot, which shares its
    # exp_name with a grid run) are listed in the CSV but left out of the summary.
    full_epochs = yaml.load((PROJECT_ROOT / "settings" / "settings.yaml").read_text(encoding="utf-8"))["training"]["epochs"]
    results = []
    for experiment in sorted(EXPERIMENTS.glob("*/")):
        metadata_path = experiment / "metadata.json"
        if not metadata_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        config = yaml.load((experiment / "config.yaml").read_text(encoding="utf-8"))
        token_args = config.get("token_encoder_args", {})
        if token_args.get("type") != "qformer" or config.get("training", {}).get("smoke_test"):
            continue

        selection_path = experiment / "checkpoints" / "selection.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.is_file() else {}

        # A run can have several evaluation runs if someone re-evaluated it; use the newest.
        eval_csvs = sorted((experiment / "evaluation").glob("*/csv/metrics.csv"),
                           key=lambda path: path.stat().st_mtime)
        row = None
        for path in reversed(eval_csvs):
            row = last_eval_row(path)
            if row:
                break

        epochs = config.get("training", {}).get("epochs")
        if row and epochs != full_epochs:
            status = f"short run ({epochs} epochs), not in summary"
        elif row:
            status = "done"
        else:
            status = "selected, not evaluated" if selection else "running/failed"

        result = {
            "exp_name": metadata.get("exp_name"),
            "encoder": metadata.get("encoder"),
            "num_queries": token_args.get("num_query_tokens"),
            "seed": metadata.get("seed"),
            "epochs": epochs,
            "status": status,
            "val_spider": selection.get("val_spider"),
            "beam": row.get("eval_selected_beam_size") if row else None,
            "experiment_id": experiment.name,
        }
        for metric in METRICS:
            value = row.get(f"eval_{metric}") if row else None
            result[metric] = float(value) if value not in (None, "") else None
        results.append(result)
    return results


def main():
    results = collect()
    if not results:
        print(f"No Q-Former experiments found under {EXPERIMENTS}")
        return

    out = PROJECT_ROOT / "outputs" / "grid_results.csv"
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {len(results)} runs to {out}\n")

    groups = defaultdict(list)
    for result in results:
        if result["status"] == "done":
            groups[(result["encoder"], result["num_queries"])].append(result)

    header = f"{'encoder':<8} {'K':>3} {'seeds':>5} " + " ".join(f"{m:>15}" for m in ("meteor", "cider", "spice", "spider"))
    print(header)
    print("-" * len(header))
    for (encoder, k), runs in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1])):
        cells = []
        for metric in ("meteor", "cider", "spice", "spider"):
            values = [run[metric] for run in runs]
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            cells.append(f"{mean:.4f}±{std:.4f}" if len(values) > 1 else f"{mean:.4f}")
        print(f"{encoder:<8} {k:>3} {len(runs):>5} " + " ".join(f"{c:>15}" for c in cells))

    unfinished = [r for r in results if r["status"] != "done"]
    if unfinished:
        print("\nNot in the summary:")
        for result in unfinished:
            print(f"  {result['exp_name']}  ({result['status']})  {result['experiment_id']}")


if __name__ == "__main__":
    main()
