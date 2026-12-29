import argparse
import csv
import json
from pathlib import Path


def load_result_files(results_dir):
    for path in sorted(Path(results_dir).glob("*_results.json")):
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["_filename"] = path.name
        yield payload


def main():
    parser = argparse.ArgumentParser(description="Summarize E2 control experiment results into CSV.")
    parser.add_argument("--results_dir", default="./e2_experiment_results")
    parser.add_argument("--output_csv", default="./e2_experiment_results/e2_summary.csv")
    args = parser.parse_args()

    rows = []
    for item in load_result_files(args.results_dir):
        rows.append(
            {
                "file": item["_filename"],
                "model": item.get("model"),
                "task": item.get("task"),
                "regularizer_mode": item.get("regularizer_mode"),
                "style_consistency_metric": item.get("style_consistency_metric"),
                "lambda_reg": item.get("lambda_reg"),
                "seed": item.get("seed"),
                "glue_accuracy": item.get("standard_eval", {}).get("eval_accuracy"),
                "advglue_accuracy": item.get("adv_eval", {}).get("eval_accuracy"),
            }
        )

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "file",
        "model",
        "task",
        "regularizer_mode",
        "style_consistency_metric",
        "lambda_reg",
        "seed",
        "glue_accuracy",
        "advglue_accuracy",
    ]

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved E2 summary CSV to {output_path}")


if __name__ == "__main__":
    main()
