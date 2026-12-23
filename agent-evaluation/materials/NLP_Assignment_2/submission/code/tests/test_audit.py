"""Offline regression tests for improved extraction and result auditing."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.audit import (
    AUDITED_COLUMNS,
    EXCLUDED_QUESTION_IDS,
    EXCLUSION_REASON,
    audit_all,
    audit_dataframe,
    audit_result_file,
    summarize_audit,
)
from src.evaluation import extract_answer


class TestImprovedExtractionPatterns(unittest.TestCase):
    def test_answer_marker_after_earlier_option_mentions(self) -> None:
        raw = (
            "与选项对照，B 选项是 4.96 mg/L。\n\n"
            "**答案：B**\n\n"
            "\\[\\boxed{B}\\]"
        )
        self.assertEqual(extract_answer(raw), "B")

    def test_markdown_multiple_answer_after_strong_marker(self) -> None:
        raw = (
            "因此正确选项是 **A、C、D**。\n\n"
            "**答案：ACD**"
        )
        self.assertEqual(extract_answer(raw), "ACD")

    def test_markdown_bold_answer_with_many_option_letters(self) -> None:
        raw = (
            "正确答案是 **B**。\n\n"
            "解析：A 正确；B 错误；C 正确；D 正确；E 正确。"
        )
        self.assertEqual(extract_answer(raw), "B")

    def test_markdown_multiple_answer_all_letters(self) -> None:
        raw = "对于鲑降钙素注射液，用药期间需注意：\n\n**答案：ABCDE**"
        self.assertEqual(extract_answer(raw), "ABCDE")

    def test_no_letter_answer_remains_empty(self) -> None:
        raw = (
            "Since the options are not listed, I infer the intended answer:\n\n"
            "**Answer: 纳洛酮 (naloxone)**"
        )
        self.assertEqual(extract_answer(raw), "")

        raw = "Since no options are provided, the drug is:\n\n**Answer: 环磷酰胺**"
        self.assertEqual(extract_answer(raw), "")


class TestAuditDataframe(unittest.TestCase):
    def _sample_dataframe(self) -> pd.DataFrame:
        rows = [
            {
                "question_id": 6,
                "question_type": "最佳选择题",
                "question": "Q6",
                "ground_truth": "B",
                "raw_response": "B",
                "predicted_answer": "B",
                "is_correct": True,
                "response_time": 0.1,
            },
            {
                "question_id": 28,
                "question_type": "综合分析选择题",
                "question": "Q28",
                "ground_truth": "B",
                "raw_response": "The answer is analyzed below.\n\n**答案：B**",
                "predicted_answer": "",
                "is_correct": False,
                "response_time": 0.2,
            },
            {
                "question_id": 21,
                "question_type": "最佳选择题",
                "question": "Q21",
                "ground_truth": "A",
                "raw_response": "Answer: 纳洛酮 (naloxone)",
                "predicted_answer": "",
                "is_correct": False,
                "response_time": 0.3,
            },
            {
                "question_id": 26,
                "question_type": "配伍选择题",
                "question": "Q26",
                "ground_truth": "C",
                "raw_response": "A",
                "predicted_answer": "A",
                "is_correct": False,
                "response_time": 0.4,
            },
            {
                "question_id": 66,
                "question_type": "配伍选择题",
                "question": "Q66",
                "ground_truth": "D",
                "raw_response": "Answer: 环磷酰胺",
                "predicted_answer": "",
                "is_correct": False,
                "response_time": 0.5,
            },
        ]
        return pd.DataFrame(rows)

    def test_audit_preserves_original_predictions_and_flags_changes(self) -> None:
        audited = audit_dataframe(self._sample_dataframe())

        self.assertEqual(list(audited.columns), AUDITED_COLUMNS)
        self.assertEqual(
            audited.loc[audited["question_id"] == 28, "original_predicted_answer"].item(),
            "",
        )
        self.assertEqual(
            audited.loc[audited["question_id"] == 28, "audited_predicted_answer"].item(),
            "B",
        )
        self.assertTrue(
            audited.loc[audited["question_id"] == 28, "prediction_changed"].item()
        )
        self.assertTrue(
            audited.loc[audited["question_id"] == 28, "audited_is_correct"].item()
        )

    def test_invalid_questions_are_explicitly_excluded(self) -> None:
        audited = audit_dataframe(self._sample_dataframe())
        invalid = audited[~audited["valid_question"]]

        self.assertEqual(
            invalid["question_id"].astype(int).tolist(), list(EXCLUDED_QUESTION_IDS)
        )
        self.assertTrue((invalid["exclusion_reason"] == EXCLUSION_REASON).all())

    def test_summary_metrics(self) -> None:
        audited = audit_dataframe(self._sample_dataframe())
        summary = summarize_audit("test", audited)

        self.assertEqual(summary["total_questions"], 5)
        self.assertEqual(summary["original_correct"], 1)
        self.assertEqual(summary["audited_correct"], 2)
        self.assertAlmostEqual(summary["original_accuracy"], 1 / 5)
        self.assertAlmostEqual(summary["audited_accuracy"], 2 / 5)
        self.assertEqual(summary["valid_question_count"], 2)
        self.assertEqual(summary["original_valid92_correct"], 1)
        self.assertEqual(summary["audited_valid92_correct"], 2)
        self.assertEqual(summary["predictions_changed"], 1)
        self.assertEqual(summary["changed_question_ids"], [28])
        self.assertEqual(summary["remaining_empty_question_ids"], [21, 66])


class TestAuditFiles(unittest.TestCase):
    def test_audit_result_file_does_not_overwrite_input(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_csv = temp_path / "few_shot_results.csv"
            output_csv = temp_path / "few_shot_results_audited.csv"

            dataframe = TestAuditDataframe()._sample_dataframe()
            dataframe.to_csv(input_csv, index=False, encoding="utf-8-sig")
            before_hash = hashlib.sha256(input_csv.read_bytes()).hexdigest()

            audited, summary = audit_result_file(input_csv, output_csv)

            after_hash = hashlib.sha256(input_csv.read_bytes()).hexdigest()
            self.assertEqual(before_hash, after_hash)
            self.assertTrue(output_csv.exists())
            self.assertEqual(list(audited.columns), AUDITED_COLUMNS)
            self.assertEqual(summary["method"], "few_shot")

    def test_audit_all_writes_three_audited_files_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            results_dir = Path(temp_dir)
            dataframe = TestAuditDataframe()._sample_dataframe()
            for filename in (
                "zero_shot_results.csv",
                "few_shot_results.csv",
                "cot_results.csv",
            ):
                dataframe.to_csv(results_dir / filename, index=False, encoding="utf-8-sig")

            report = audit_all(results_dir)

            self.assertEqual(
                set(report["methods"]), {"zero_shot", "few_shot", "cot"}
            )
            self.assertEqual(
                report["excluded_question_ids"], list(EXCLUDED_QUESTION_IDS)
            )
            for method in report["methods"]:
                self.assertTrue(
                    (results_dir / f"{method}_results_audited.csv").exists()
                )
            self.assertTrue((results_dir / "audit_report.json").exists())


if __name__ == "__main__":
    unittest.main()
