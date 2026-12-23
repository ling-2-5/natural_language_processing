"""Offline audit of saved experiment results using improved extraction."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation import extract_answer, is_correct

EXCLUDED_QUESTION_IDS = (21, 26, 66)
EXCLUSION_REASON = "no non-empty options in the original dataset"

METHOD_FILES = {
    "zero_shot": "zero_shot_results.csv",
    "few_shot": "few_shot_results.csv",
    "cot": "cot_results.csv",
}

AUDITED_COLUMNS = [
    "question_id",
    "question_type",
    "question",
    "ground_truth",
    "raw_response",
    "response_time",
    "original_predicted_answer",
    "audited_predicted_answer",
    "original_is_correct",
    "audited_is_correct",
    "prediction_changed",
    "valid_question",
    "exclusion_reason",
]


def audit_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Re-extract predictions from raw responses without changing the originals."""

    required = {
        "question_id",
        "question_type",
        "question",
        "ground_truth",
        "raw_response",
        "predicted_answer",
        "is_correct",
        "response_time",
    }
    missing = required - set(dataframe.columns)
    if missing:
        raise ValueError(f"Result CSV is missing required columns: {sorted(missing)}")

    original_predictions = (
        dataframe["predicted_answer"].fillna("").astype(str).str.strip().str.upper()
    )
    audited_predictions = (
        dataframe["raw_response"].fillna("").astype(str).map(extract_answer)
    )

    original_correct = dataframe["is_correct"].astype(bool)
    audited_correct = pd.Series(
        [
            is_correct(predicted, truth)
            for predicted, truth in zip(
                audited_predictions, dataframe["ground_truth"], strict=True
            )
        ],
        index=dataframe.index,
    )

    excluded = dataframe["question_id"].isin(EXCLUDED_QUESTION_IDS)
    valid_question = ~excluded

    result = pd.DataFrame(
        {
            "question_id": dataframe["question_id"],
            "question_type": dataframe["question_type"],
            "question": dataframe["question"],
            "ground_truth": dataframe["ground_truth"],
            "raw_response": dataframe["raw_response"],
            "response_time": dataframe["response_time"],
            "original_predicted_answer": original_predictions,
            "audited_predicted_answer": audited_predictions,
            "original_is_correct": original_correct,
            "audited_is_correct": audited_correct,
            "prediction_changed": original_predictions != audited_predictions,
            "valid_question": valid_question,
            "exclusion_reason": excluded.map(
                lambda is_excluded: EXCLUSION_REASON if is_excluded else ""
            ),
        },
        columns=AUDITED_COLUMNS,
    )
    return result


def summarize_audit(method: str, audited: pd.DataFrame) -> dict[str, Any]:
    """Build original, audited, and valid-92 metrics for one method."""

    valid = audited[audited["valid_question"]]
    changed = audited[audited["prediction_changed"]]
    empty = audited[audited["audited_predicted_answer"] == ""]

    original_correct = int(audited["original_is_correct"].sum())
    audited_correct = int(audited["audited_is_correct"].sum())
    original_valid_correct = int(valid["original_is_correct"].sum())
    audited_valid_correct = int(valid["audited_is_correct"].sum())

    return {
        "method": method,
        "total_questions": len(audited),
        "original_correct": original_correct,
        "original_accuracy": original_correct / len(audited),
        "audited_correct": audited_correct,
        "audited_accuracy": audited_correct / len(audited),
        "original_valid92_correct": original_valid_correct,
        "original_valid92_accuracy": original_valid_correct / len(valid),
        "audited_valid92_correct": audited_valid_correct,
        "audited_valid92_accuracy": audited_valid_correct / len(valid),
        "valid_question_count": len(valid),
        "predictions_changed": len(changed),
        "changed_question_ids": changed["question_id"].astype(int).tolist(),
        "remaining_empty_count": len(empty),
        "remaining_empty_question_ids": empty["question_id"].astype(int).tolist(),
        "excluded_question_ids": list(EXCLUDED_QUESTION_IDS),
        "exclusion_reason": EXCLUSION_REASON,
    }


def audit_result_file(input_csv: str | Path, output_csv: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit one result CSV and write a separate audited CSV."""

    input_csv = Path(input_csv)
    output_csv = Path(output_csv)
    original = pd.read_csv(input_csv, encoding="utf-8-sig")
    audited = audit_dataframe(original)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    audited.to_csv(output_csv, index=False, encoding="utf-8-sig")
    method = input_csv.stem.replace("_results", "")
    return audited, summarize_audit(method, audited)


def audit_all(results_dir: str | Path = "results") -> dict[str, Any]:
    """Audit all saved methods and write audited CSVs plus an audit report."""

    results_dir = Path(results_dir)
    report: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "results_dir": str(results_dir),
        "excluded_question_ids": list(EXCLUDED_QUESTION_IDS),
        "exclusion_reason": EXCLUSION_REASON,
        "methods": {},
    }

    for method, filename in METHOD_FILES.items():
        input_csv = results_dir / filename
        output_csv = results_dir / filename.replace("_results.csv", "_results_audited.csv")
        _, summary = audit_result_file(input_csv, output_csv)
        report["methods"][method] = summary

    report_path = results_dir / "audit_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
