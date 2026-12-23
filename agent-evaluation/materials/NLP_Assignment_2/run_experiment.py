"""Command-line runner for the Zero-shot, Few-shot, and CoT experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.experiment import DATA_PATH, METHOD_SPECS, RESULTS_DIR, run_experiment
from src.evaluation import calculate_accuracy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one NLP Task 1 experiment method.")
    parser.add_argument(
        "--method",
        required=True,
        choices=sorted(METHOD_SPECS),
        help="Experiment method to run.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Development only: run only the first N evaluation questions.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory for result CSV and metadata files.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_PATH,
        help="Path to the exam JSON dataset.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        dataframe = run_experiment(
            method=args.method,
            limit=args.limit,
            output_dir=args.output_dir,
            data_path=args.data,
        )
    except Exception as exc:
        print(f"Experiment failed: {exc}")
        raise SystemExit(1) from exc

    correct_count = int(dataframe["is_correct"].sum())
    accuracy = calculate_accuracy(correct_count, len(dataframe))
    spec = METHOD_SPECS[args.method]

    pd.set_option("display.max_colwidth", 60)
    print("\nResults:")
    print(
        dataframe[
            ["question_id", "question_type", "ground_truth", "predicted_answer", "is_correct"]
        ].to_string(index=False)
    )
    print(f"\nAccuracy: {accuracy:.2%} ({correct_count}/{len(dataframe)})")
    print(f"Results saved to: {args.output_dir / spec.results_filename}")
    print(f"Metadata saved to: {args.output_dir / spec.metadata_filename}")


if __name__ == "__main__":
    main()
