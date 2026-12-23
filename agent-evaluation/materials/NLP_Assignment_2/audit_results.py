"""Run an offline audit of the saved experiment results."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.audit import audit_all


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit saved experiment results offline.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing the original experiment CSVs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = audit_all(args.results_dir)

    print("Audit complete. Excluded questions:", report["excluded_question_ids"])
    print(f"Reason: {report['exclusion_reason']}\n")

    for method, summary in report["methods"].items():
        print(method)
        print(
            f"  95-question accuracy: {summary['original_accuracy']:.2%} -> "
            f"{summary['audited_accuracy']:.2%} "
            f"({summary['original_correct']} -> {summary['audited_correct']})"
        )
        print(
            f"  92-question accuracy: {summary['original_valid92_accuracy']:.2%} -> "
            f"{summary['audited_valid92_accuracy']:.2%} "
            f"({summary['original_valid92_correct']} -> "
            f"{summary['audited_valid92_correct']})"
        )
        print(f"  predictions changed: {summary['predictions_changed']}")
        print(f"  changed IDs: {summary['changed_question_ids']}")
        print(f"  remaining empty predictions: {summary['remaining_empty_question_ids']}")

    print(f"\nReport saved to: {args.results_dir / 'audit_report.json'}")


if __name__ == "__main__":
    main()
