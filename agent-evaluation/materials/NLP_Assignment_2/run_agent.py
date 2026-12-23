"""Run the Self-Verification Agent experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.agent import run_agent_experiment
from src.experiment import DATA_PATH, RESULTS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Task 1 Self-Verification Agent.")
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
        help="Directory for Agent result CSV and metadata.",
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
        dataframe = run_agent_experiment(
            limit=args.limit,
            output_dir=args.output_dir,
            data_path=args.data,
        )
    except Exception as exc:
        print(f"Agent experiment failed: {exc}")
        raise SystemExit(1) from exc

    print("\nAgent results summary:")
    print(
        dataframe[
            [
                "question_id",
                "question_type",
                "ground_truth",
                "initial_answer",
                "final_answer",
                "verifier_decision",
                "revision_count",
                "llm_call_count",
                "is_correct",
                "status",
            ]
        ].to_string(index=False)
    )

    total = len(dataframe)
    correct = int(dataframe["is_correct"].sum())
    print(f"\nAccuracy on all {total}: {correct / total:.2%} ({correct}/{total})")

    invalid = dataframe[dataframe["status"] == "invalid_input"]
    valid = dataframe[dataframe["status"] != "invalid_input"]
    if len(valid):
        valid_correct = int(valid["is_correct"].sum())
        print(
            f"Accuracy on {len(valid)} valid: {valid_correct / len(valid):.2%} "
            f"({valid_correct}/{len(valid)})"
        )

    print(f"Invalid input questions: {len(invalid)}")
    print(f"Results saved to: {args.output_dir / 'agent_results.csv'}")
    print(f"Metadata saved to: {args.output_dir / 'agent_metadata.json'}")


if __name__ == "__main__":
    main()
