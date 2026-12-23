"""Offline tests for Few-shot, Chain-of-Thought, and the experiment runner."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import src.experiment as experiment
from src.config import Config
from src.data_loader import load_dataset
from src.evaluation import extract_answer
from src.prompting import (
    COT_PROMPT_PATH,
    FEW_SHOT_PROMPT_PATH,
    build_cot_prompt,
    build_few_shot_prompt,
    load_template,
)

DATA_PATH = experiment.DATA_PATH
FEW_SHOT_MARKER = "Now answer the actual evaluation question below."


class TestDatasetSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_dataset(DATA_PATH)
        cls.demonstrations, cls.evaluation = experiment.split_dataset(cls.dataset)

    def test_split_sizes(self) -> None:
        self.assertEqual(len(self.demonstrations), 5)
        self.assertEqual(len(self.evaluation), 95)

    def test_evaluation_ids_are_original_positions(self) -> None:
        ids = [question_id for question_id, _ in self.evaluation]
        self.assertEqual(ids, list(range(6, 101)))

    def test_demonstration_questions_excluded_from_evaluation(self) -> None:
        evaluation_ids = {question_id for question_id, _ in self.evaluation}
        demonstration_ids = set(range(1, 6))
        self.assertTrue(evaluation_ids.isdisjoint(demonstration_ids))
        self.assertNotIn(1, evaluation_ids)
        self.assertNotIn(5, evaluation_ids)

    def test_evaluation_uses_original_question_objects(self) -> None:
        first_id, first_question = self.evaluation[0]
        self.assertEqual(first_id, 6)
        self.assertEqual(first_question["question"], self.dataset[5]["question"])


class TestPromptConstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_dataset(DATA_PATH)
        cls.demonstrations, cls.evaluation = experiment.split_dataset(cls.dataset)
        cls.few_shot_template = load_template(FEW_SHOT_PROMPT_PATH)
        cls.cot_template = load_template(COT_PROMPT_PATH)

    def test_few_shot_prompt_contains_all_demonstrations(self) -> None:
        question = self.evaluation[0][1]
        prompt = build_few_shot_prompt(
            question, self.demonstrations, self.few_shot_template
        )

        for index, demo in enumerate(self.demonstrations, start=1):
            self.assertIn(f"Example {index}", prompt)
            self.assertIn(demo["question"], prompt)
            self.assertIn(demo["question_type"], prompt)
            self.assertIn(f"Correct answer: {demo['answer']}", prompt)

        self.assertIn(FEW_SHOT_MARKER, prompt)
        self.assertIn(question["question"], prompt)
        self.assertIn(question["question_type"], prompt)
        for letter, text in question["option"].items():
            if str(text).strip():
                self.assertIn(f"{letter}. {text}", prompt)

    def test_few_shot_prompt_excludes_analysis(self) -> None:
        question = self.evaluation[0][1]
        prompt = build_few_shot_prompt(
            question, self.demonstrations, self.few_shot_template
        )

        for demo in self.demonstrations:
            if demo["analysis"]:
                self.assertNotIn(demo["analysis"], prompt)
        if question["analysis"]:
            self.assertNotIn(question["analysis"], prompt)

    def test_few_shot_prompt_does_not_leak_evaluation_answer(self) -> None:
        question = self.evaluation[0][1]
        prompt = build_few_shot_prompt(
            question, self.demonstrations, self.few_shot_template
        )
        evaluation_section = prompt.split(FEW_SHOT_MARKER, 1)[1]

        self.assertNotIn(f"Correct answer: {question['answer']}", evaluation_section)
        self.assertNotIn(question["analysis"], evaluation_section)

    def test_few_shot_requires_demonstrations(self) -> None:
        question = self.evaluation[0][1]
        with self.assertRaises(ValueError):
            build_few_shot_prompt(question, [])

    def test_cot_prompt_construction(self) -> None:
        question = self.evaluation[0][1]
        prompt = build_cot_prompt(question, self.cot_template)

        self.assertIn("Analyze the question and each option", prompt)
        self.assertIn("Final Answer: B", prompt)
        self.assertIn("Final Answer: BCDE", prompt)
        self.assertIn(question["question"], prompt)
        self.assertIn(question["question_type"], prompt)
        self.assertIn(question["option"]["A"], prompt)
        self.assertNotIn(question["analysis"], prompt)
        self.assertNotIn("Correct answer:", prompt)

    def test_no_evaluation_analysis_or_answer_leaks_across_all_questions(self) -> None:
        for _, question in self.evaluation:
            few_shot = build_few_shot_prompt(
                question, self.demonstrations, self.few_shot_template
            )
            cot = build_cot_prompt(question, self.cot_template)
            evaluation_section = few_shot.split(FEW_SHOT_MARKER, 1)[1]

            if question["analysis"]:
                self.assertNotIn(question["analysis"], few_shot)
                self.assertNotIn(question["analysis"], cot)
            self.assertNotIn(f"Correct answer: {question['answer']}", evaluation_section)
            self.assertNotIn("Correct answer:", cot)


class TestCoTAnswerExtraction(unittest.TestCase):
    def test_final_answer_marker_is_used(self) -> None:
        cases = {
            "Option A is wrong. Option B matches. Final Answer: B": "B",
            "Reasoning about all options.\nFinal Answer: BCDE": "BCDE",
            "Some reasoning.\n**Final Answer:** C": "C",
            "Reasoning.\nFinal Answer: B, C, D, E": "BCDE",
            "推理过程。\n最终答案：D": "D",
            "The answer could be A, but the final choice is C.\nFinal Answer: C": "C",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(extract_answer(raw), expected)

    def test_missing_final_answer_is_invalid(self) -> None:
        self.assertEqual(extract_answer("Reasoning only, no decision."), "")
        self.assertEqual(extract_answer("Final Answer: "), "")


class TestExperimentRunner(unittest.TestCase):
    def _run_mocked(
        self,
        method: str,
        output_dir: Path,
        limit: int = 3,
        response: str = "B",
    ) -> pd.DataFrame:
        fake_config = Config(
            api_key="dummy",
            base_url="https://api.deepseek.com",
            model="deepseek-chat",
            temperature=0.0,
            top_p=1.0,
            max_tokens=1024,
        )
        with (
            patch.object(experiment, "load_config", return_value=fake_config),
            patch.object(experiment, "get_llm", return_value=object()),
            patch.object(experiment, "generate_response", return_value=response),
        ):
            return experiment.run_experiment(
                method=method,
                limit=limit,
                output_dir=output_dir,
                data_path=DATA_PATH,
            )

    def test_result_columns_and_ids_are_consistent_across_methods(self) -> None:
        ids_by_method = {}

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            for method in experiment.METHOD_SPECS:
                with self.subTest(method=method):
                    dataframe = self._run_mocked(method, output_dir)

                    self.assertEqual(list(dataframe.columns), experiment.RESULT_COLUMNS)
                    self.assertEqual(dataframe["question_id"].tolist(), [6, 7, 8])
                    self.assertEqual(dataframe["question_type"].tolist(), [
                        load_dataset(DATA_PATH)[5]["question_type"],
                        load_dataset(DATA_PATH)[6]["question_type"],
                        load_dataset(DATA_PATH)[7]["question_type"],
                    ])

                    spec = experiment.METHOD_SPECS[method]
                    csv_path = output_dir / spec.results_filename
                    metadata_path = output_dir / spec.metadata_filename

                    self.assertTrue(csv_path.exists())
                    self.assertTrue(metadata_path.exists())

                    saved = pd.read_csv(csv_path, encoding="utf-8-sig")
                    self.assertEqual(list(saved.columns), experiment.RESULT_COLUMNS)

                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    self.assertEqual(metadata["method_key"], method)
                    self.assertEqual(metadata["model"], "deepseek-chat")
                    self.assertEqual(metadata["temperature"], 0.0)
                    self.assertEqual(metadata["top_p"], 1.0)
                    self.assertEqual(metadata["max_tokens"], 1024)
                    self.assertEqual(metadata["evaluation_question_count"], 3)
                    self.assertEqual(metadata["api_error_count"], 0)
                    self.assertEqual(metadata["empty_response_count"], 0)
                    self.assertIn("accuracy", metadata)
                    self.assertIn("timestamp", metadata)

                    ids_by_method[method] = dataframe["question_id"].tolist()

        self.assertEqual(ids_by_method["zero_shot"], ids_by_method["few_shot"])
        self.assertEqual(ids_by_method["zero_shot"], ids_by_method["cot"])

    def test_api_errors_and_empty_responses_are_recorded(self) -> None:
        fake_config = Config(
            api_key="dummy",
            base_url="https://api.deepseek.com",
            model="deepseek-chat",
            temperature=0.0,
            top_p=1.0,
            max_tokens=1024,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            metadata_path = output_dir / experiment.METHOD_SPECS["cot"].metadata_filename

            with (
                patch.object(experiment, "load_config", return_value=fake_config),
                patch.object(experiment, "get_llm", return_value=object()),
                patch.object(
                    experiment,
                    "generate_response",
                    side_effect=[RuntimeError("simulated failure"), "", "B"],
                ),
            ):
                dataframe = experiment.run_experiment(
                    method="cot",
                    limit=3,
                    output_dir=output_dir,
                    data_path=DATA_PATH,
                )

            self.assertIn("[API ERROR]", dataframe.loc[0, "raw_response"])
            self.assertEqual(dataframe.loc[0, "predicted_answer"], "")
            self.assertFalse(dataframe.loc[0, "is_correct"])

            self.assertEqual(dataframe.loc[1, "raw_response"], "")
            self.assertEqual(dataframe.loc[1, "predicted_answer"], "")
            self.assertFalse(dataframe.loc[1, "is_correct"])

            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["api_error_count"], 1)
            self.assertEqual(metadata["empty_response_count"], 1)
            self.assertEqual(metadata["errors"][0]["question_id"], 6)
            self.assertIn("simulated failure", metadata["errors"][0]["error"])

    def test_evaluation_excludes_first_five_questions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataframe = self._run_mocked("few_shot", Path(temp_dir), limit=95)
        self.assertEqual(len(dataframe), 95)
        self.assertEqual(dataframe["question_id"].tolist(), list(range(6, 101)))
        self.assertNotIn(1, dataframe["question_id"].tolist())
        self.assertNotIn(5, dataframe["question_id"].tolist())


if __name__ == "__main__":
    unittest.main()
