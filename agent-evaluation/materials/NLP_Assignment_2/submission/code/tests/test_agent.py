"""Offline tests for the Self-Verification Agent."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import src.agent as agent
from src.config import Config
from src.data_loader import load_dataset
from src.experiment import DATA_PATH
from src.prompting import (
    build_agent_revision_prompt,
    build_agent_solver_prompt,
    build_agent_verifier_prompt,
)


def _question(question_id: int) -> dict:
    dataset = load_dataset(DATA_PATH)
    return dataset[question_id - 1]


class TestAgentWorkflows(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.templates = agent.load_agent_templates()

    def test_valid_accept_workflow(self) -> None:
        responses = [
            "Answer: B\nExplanation: B is the best option.",
            "Decision: ACCEPT\nFeedback: The answer is valid.",
        ]
        with patch.object(
            agent, "generate_response", side_effect=responses
        ) as mocked:
            row = agent.run_agent_question(
                6, _question(6), object(), self.templates
            )

        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(row["initial_answer"], "B")
        self.assertEqual(row["final_answer"], "B")
        self.assertEqual(row["verifier_decision"], "ACCEPT")
        self.assertEqual(row["revision_count"], 0)
        self.assertEqual(row["llm_call_count"], 2)
        self.assertEqual(row["status"], "accepted")
        self.assertTrue(row["is_correct"])
        self.assertEqual(len(json.loads(row["interaction_history"])), 2)

    def test_revise_then_corrected_answer(self) -> None:
        feedback = "B is correct because the other options are unsuitable."
        responses = [
            "Answer: A\nExplanation: A seems plausible.",
            f"Decision: REVISE\nFeedback: {feedback}",
            "Answer: B\nExplanation: Corrected answer.",
        ]
        with patch.object(
            agent, "generate_response", side_effect=responses
        ) as mocked:
            row = agent.run_agent_question(
                6, _question(6), object(), self.templates
            )

        self.assertEqual(mocked.call_count, 3)
        self.assertEqual(row["initial_answer"], "A")
        self.assertEqual(row["final_answer"], "B")
        self.assertEqual(row["verifier_decision"], "REVISE")
        self.assertEqual(row["revision_count"], 1)
        self.assertEqual(row["llm_call_count"], 3)
        self.assertEqual(row["status"], "revised")
        self.assertTrue(row["is_correct"])

        revision_prompt = mocked.call_args_list[2].args[1]
        self.assertIn(feedback, revision_prompt)

    def test_maximum_one_revision(self) -> None:
        responses = [
            "Answer: A\nExplanation: First attempt.",
            "Decision: REVISE\nFeedback: Please change the answer.",
            "Answer: C\nExplanation: Revision attempt.",
        ]
        with patch.object(
            agent, "generate_response", side_effect=responses
        ) as mocked:
            row = agent.run_agent_question(
                6, _question(6), object(), self.templates
            )

        self.assertEqual(mocked.call_count, 3)
        self.assertEqual(row["revision_count"], 1)
        self.assertEqual(row["final_answer"], "C")
        self.assertEqual(row["status"], "revised")
        self.assertFalse(row["is_correct"])

    def test_malformed_verifier_response(self) -> None:
        responses = [
            "Answer: B\nExplanation: B is the best option.",
            "The answer looks fine to me.",
        ]
        with patch.object(
            agent, "generate_response", side_effect=responses
        ) as mocked:
            row = agent.run_agent_question(
                6, _question(6), object(), self.templates
            )

        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(row["verifier_decision"], "MALFORMED")
        self.assertEqual(row["status"], "verifier_malformed")
        self.assertEqual(row["final_answer"], "B")
        self.assertEqual(row["revision_count"], 0)
        self.assertTrue(row["is_correct"])
        history = json.loads(row["interaction_history"])
        self.assertTrue(any(item.get("event") == "verifier_malformed" for item in history))

    def test_negated_decision_keyword_is_malformed(self) -> None:
        responses = [
            "Answer: B\nExplanation: B is the best option.",
            "I cannot ACCEPT this answer because the explanation is incomplete.",
        ]
        with patch.object(agent, "generate_response", side_effect=responses) as mocked:
            row = agent.run_agent_question(
                6, _question(6), object(), self.templates
            )

        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(row["verifier_decision"], "MALFORMED")
        self.assertEqual(row["status"], "verifier_malformed")
        self.assertEqual(row["final_answer"], "B")
        self.assertEqual(row["revision_count"], 0)

    def test_bare_verifier_decision_line_is_supported(self) -> None:
        decision, feedback, malformed = agent.parse_verifier_response("**REVISE**.")
        self.assertEqual(decision, "REVISE")
        self.assertEqual(feedback, "**REVISE**.")
        self.assertEqual(malformed, "")

    def test_conflicting_verifier_decisions_are_malformed(self) -> None:
        responses = [
            "Answer: B\nExplanation: B is the best option.",
            "Decision: ACCEPT\nFeedback: valid\nDecision: REVISE\nFeedback: invalid",
        ]
        with patch.object(agent, "generate_response", side_effect=responses):
            row = agent.run_agent_question(
                6, _question(6), object(), self.templates
            )

        self.assertEqual(row["verifier_decision"], "MALFORMED")
        self.assertEqual(row["status"], "verifier_malformed")
        self.assertEqual(row["final_answer"], "B")
        self.assertEqual(row["revision_count"], 0)

    def test_invalid_questions_make_no_llm_calls(self) -> None:
        for question_id in (21, 26, 66):
            with self.subTest(question_id=question_id):
                with patch.object(agent, "generate_response") as mocked:
                    row = agent.run_agent_question(
                        question_id, _question(question_id), object(), self.templates
                    )

                self.assertEqual(mocked.call_count, 0)
                self.assertEqual(row["status"], "invalid_input")
                self.assertEqual(row["llm_call_count"], 0)
                self.assertEqual(row["initial_answer"], "")
                self.assertEqual(row["final_answer"], "")
                self.assertFalse(row["is_correct"])
                history = json.loads(row["interaction_history"])
                self.assertEqual(history[0]["event"], "skipped_invalid_input")


class TestAgentPromptSafety(unittest.TestCase):
    def test_no_ground_truth_or_analysis_in_agent_prompts(self) -> None:
        question = _question(6)
        solver = build_agent_solver_prompt(question)
        verifier = build_agent_verifier_prompt(question, "B", "Explanation text.")
        revision = build_agent_revision_prompt(
            question, "B", "Explanation text.", "Verifier feedback text."
        )

        for prompt in (solver, verifier, revision):
            if question["analysis"]:
                self.assertNotIn(question["analysis"], prompt)
            self.assertNotIn("ground truth", prompt.lower())
            self.assertNotIn("Correct answer:", prompt)
            self.assertNotIn("official analysis", prompt.lower())


class TestAgentRunner(unittest.TestCase):
    def test_full_runner_mocked_metadata_and_invalid_questions(self) -> None:
        fake_config = Config(
            api_key="dummy",
            base_url="https://api.deepseek.com",
            model="deepseek-chat",
            temperature=0.0,
            top_p=1.0,
            max_tokens=1024,
        )

        def fake_response(llm: object, prompt: str) -> str:
            if "independent verifier" in prompt:
                return "Decision: ACCEPT\nFeedback: valid"
            return "Answer: B\nExplanation: B is correct."

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            with (
                patch.object(agent, "load_config", return_value=fake_config),
                patch.object(agent, "get_llm", return_value=object()),
                patch.object(agent, "generate_response", side_effect=fake_response) as mocked,
            ):
                dataframe = agent.run_agent_experiment(
                    output_dir=output_dir, data_path=DATA_PATH
                )

            self.assertEqual(len(dataframe), 95)
            self.assertEqual(dataframe["question_id"].tolist(), list(range(6, 101)))
            self.assertEqual(list(dataframe.columns), agent.AGENT_COLUMNS)

            invalid = dataframe[dataframe["status"] == "invalid_input"]
            self.assertEqual(invalid["question_id"].tolist(), [21, 26, 66])
            self.assertEqual(mocked.call_count, 92 * 2)

            csv_path = output_dir / "agent_results.csv"
            metadata_path = output_dir / "agent_metadata.json"
            self.assertTrue(csv_path.exists())
            self.assertTrue(metadata_path.exists())

            saved = pd.read_csv(csv_path, encoding="utf-8-sig")
            self.assertEqual(list(saved.columns), agent.AGENT_COLUMNS)

            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["model"], "deepseek-chat")
            self.assertEqual(metadata["temperature"], 0.0)
            self.assertEqual(metadata["top_p"], 1.0)
            self.assertEqual(metadata["max_tokens"], 1024)
            self.assertEqual(metadata["total_question_count"], 95)
            self.assertEqual(metadata["invalid_input_count"], 3)
            self.assertEqual(metadata["api_error_count"], 0)
            self.assertEqual(metadata["rate_denominator"], 92)
            self.assertEqual(metadata["revision_rate"], 0.0)
            self.assertEqual(metadata["accept_rate"], 1.0)
            self.assertEqual(metadata["revise_rate"], 0.0)
            self.assertIn("accuracy_95", metadata)
            self.assertIn("accuracy_92", metadata)
            self.assertIn("average_response_time", metadata)
            self.assertIn("average_llm_calls_per_question", metadata)


if __name__ == "__main__":
    unittest.main()
