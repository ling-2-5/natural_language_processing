"""Self-Verification Agent for Task 1."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
from tqdm import tqdm

from src.config import load_config
from src.data_loader import load_dataset
from src.evaluation import extract_answer, is_correct
from src.experiment import DATA_PATH, RESULTS_DIR, split_dataset
from src.llm_client import generate_response, get_llm
from src.prompting import (
    AGENT_REVISION_PROMPT_PATH,
    AGENT_SOLVER_PROMPT_PATH,
    AGENT_VERIFIER_PROMPT_PATH,
    build_agent_revision_prompt,
    build_agent_solver_prompt,
    build_agent_verifier_prompt,
    load_template,
)

AGENT_COLUMNS = [
    "question_id",
    "question_type",
    "ground_truth",
    "initial_answer",
    "final_answer",
    "is_correct",
    "verifier_decision",
    "verifier_feedback",
    "revision_count",
    "llm_call_count",
    "response_time",
    "raw_solver_response",
    "raw_verifier_response",
    "interaction_history",
    "status",
]

_EXPLANATION_RE = re.compile(
    r"(?:explanation|reasoning|解析|解释)\s*\**\s*[:：]\s*(.*)", re.IGNORECASE | re.DOTALL
)
_DECISION_RE = re.compile(
    r"(?:decision|决定|结论)\s*\**\s*(?:is|为)?\s*\**\s*[:：]?\s*\**\s*(ACCEPT|REVISE)\b",
    re.IGNORECASE,
)
_FEEDBACK_RE = re.compile(
    r"(?:feedback|反馈)\s*\**\s*[:：]\s*(.*)", re.IGNORECASE | re.DOTALL
)
_STANDALONE_DECISION_RE = re.compile(
    r"(?m)^\s*(?:[-*]\s*)?\**\s*(ACCEPT|REVISE)\s*\**\s*[.!。]?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AgentTemplates:
    solver: str
    verifier: str
    revision: str


def load_agent_templates() -> AgentTemplates:
    """Load the Agent's three prompt templates."""

    return AgentTemplates(
        solver=load_template(AGENT_SOLVER_PROMPT_PATH),
        verifier=load_template(AGENT_VERIFIER_PROMPT_PATH),
        revision=load_template(AGENT_REVISION_PROMPT_PATH),
    )


def has_non_empty_options(question: Mapping[str, Any]) -> bool:
    """Return True when the question provides at least one non-empty option."""

    options = question.get("option") or {}
    return any(str(value).strip() for value in options.values())


def extract_explanation(response: str) -> str:
    """Extract the solver's explanation, falling back to the full response."""

    text = (response or "").strip()
    match = _EXPLANATION_RE.search(text)
    if match:
        return match.group(1).strip()
    return text


def parse_verifier_response(raw_response: str) -> tuple[str, str, str]:
    """Parse ``ACCEPT``/``REVISE`` and feedback from a verifier response.

    Returns ``(decision, feedback, malformed_reason)``. A malformed response
    returns decision ``MALFORMED`` and a non-empty reason.
    """

    text = (raw_response or "").strip()
    if not text:
        return "MALFORMED", "", "empty verifier response"

    decision_matches = list(_DECISION_RE.finditer(text))
    if decision_matches:
        decisions = {match.group(1).upper() for match in decision_matches}
        if len(decisions) != 1:
            return "MALFORMED", "", "conflicting ACCEPT/REVISE decisions"
        decision = next(iter(decisions))
    else:
        found = {item.upper() for item in _STANDALONE_DECISION_RE.findall(text)}
        if len(found) != 1:
            return "MALFORMED", "", "missing or ambiguous ACCEPT/REVISE decision"
        decision = next(iter(found))

    feedback_match = _FEEDBACK_RE.search(text)
    feedback = feedback_match.group(1).strip() if feedback_match else ""
    if not feedback:
        feedback = text
    return decision, feedback, ""


def _base_row(question_id: int, question: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "question_id": question_id,
        "question_type": question.get("question_type", ""),
        "ground_truth": question.get("answer"),
        "initial_answer": "",
        "final_answer": "",
        "is_correct": False,
        "verifier_decision": "NOT_RUN",
        "verifier_feedback": "",
        "revision_count": 0,
        "llm_call_count": 0,
        "response_time": 0.0,
        "raw_solver_response": "",
        "raw_verifier_response": "",
        "interaction_history": "[]",
        "status": "",
    }


def _finalize(
    row: dict[str, Any], history: list[dict[str, Any]], start: float
) -> dict[str, Any]:
    row["response_time"] = round(time.perf_counter() - start, 4)
    row["interaction_history"] = json.dumps(history, ensure_ascii=False)
    return row


def run_agent_question(
    question_id: int,
    question: Mapping[str, Any],
    llm: Any,
    templates: AgentTemplates,
) -> dict[str, Any]:
    """Run one Self-Verification Agent episode.

    At most two solver calls and one verifier call are made.
    """

    row = _base_row(question_id, question)

    if not has_non_empty_options(question):
        row["status"] = "invalid_input"
        row["interaction_history"] = json.dumps(
            [
                {
                    "role": "system",
                    "event": "skipped_invalid_input",
                    "reason": "question has no non-empty options",
                }
            ],
            ensure_ascii=False,
        )
        return row

    history: list[dict[str, Any]] = []
    start = time.perf_counter()
    ground_truth = question.get("answer")

    solver_prompt = build_agent_solver_prompt(question, templates.solver)
    row["llm_call_count"] += 1
    try:
        solver_raw = generate_response(llm, solver_prompt)
    except Exception as exc:
        error_message = str(exc)
        row["status"] = "solver_api_error"
        row["raw_solver_response"] = f"[API ERROR] {error_message}"
        history.append(
            {
                "role": "solver_initial",
                "prompt": solver_prompt,
                "error": error_message,
            }
        )
        return _finalize(row, history, start)

    row["raw_solver_response"] = solver_raw
    initial_answer = extract_answer(solver_raw)
    initial_explanation = extract_explanation(solver_raw)
    row["initial_answer"] = initial_answer
    history.append(
        {
            "role": "solver_initial",
            "prompt": solver_prompt,
            "response": solver_raw,
            "answer": initial_answer,
            "explanation": initial_explanation,
        }
    )

    if not initial_answer:
        row["status"] = "solver_malformed"
        return _finalize(row, history, start)

    verifier_prompt = build_agent_verifier_prompt(
        question, initial_answer, initial_explanation, templates.verifier
    )
    row["llm_call_count"] += 1
    try:
        verifier_raw = generate_response(llm, verifier_prompt)
    except Exception as exc:
        error_message = str(exc)
        row["status"] = "verifier_api_error"
        row["verifier_decision"] = "ERROR"
        row["verifier_feedback"] = error_message
        row["raw_verifier_response"] = f"[API ERROR] {error_message}"
        row["final_answer"] = initial_answer
        row["is_correct"] = is_correct(initial_answer, ground_truth)
        history.append(
            {
                "role": "verifier",
                "prompt": verifier_prompt,
                "error": error_message,
            }
        )
        return _finalize(row, history, start)

    row["raw_verifier_response"] = verifier_raw
    decision, feedback, malformed_reason = parse_verifier_response(verifier_raw)
    row["verifier_decision"] = decision
    row["verifier_feedback"] = feedback
    history.append(
        {
            "role": "verifier",
            "prompt": verifier_prompt,
            "response": verifier_raw,
            "decision": decision,
            "feedback": feedback,
            "malformed": bool(malformed_reason),
        }
    )

    if malformed_reason:
        row["status"] = "verifier_malformed"
        row["final_answer"] = initial_answer
        row["is_correct"] = is_correct(initial_answer, ground_truth)
        history.append(
            {
                "role": "system",
                "event": "verifier_malformed",
                "reason": malformed_reason,
            }
        )
        return _finalize(row, history, start)

    if decision == "ACCEPT":
        row["status"] = "accepted"
        row["final_answer"] = initial_answer
        row["is_correct"] = is_correct(initial_answer, ground_truth)
        return _finalize(row, history, start)

    # REVISE: use the verifier's feedback in a single revision request.
    revision_prompt = build_agent_revision_prompt(
        question,
        initial_answer,
        initial_explanation,
        feedback,
        templates.revision,
    )
    row["llm_call_count"] += 1
    try:
        revised_raw = generate_response(llm, revision_prompt)
    except Exception as exc:
        error_message = str(exc)
        row["status"] = "revision_api_error"
        row["revision_count"] = 1
        row["final_answer"] = initial_answer
        row["is_correct"] = is_correct(initial_answer, ground_truth)
        history.append(
            {
                "role": "solver_revision",
                "prompt": revision_prompt,
                "error": error_message,
            }
        )
        return _finalize(row, history, start)

    revised_answer = extract_answer(revised_raw)
    revised_explanation = extract_explanation(revised_raw)
    row["revision_count"] = 1
    history.append(
        {
            "role": "solver_revision",
            "prompt": revision_prompt,
            "response": revised_raw,
            "answer": revised_answer,
            "explanation": revised_explanation,
        }
    )

    if revised_answer:
        row["final_answer"] = revised_answer
        row["status"] = "revised"
    else:
        row["final_answer"] = initial_answer
        row["status"] = "revision_malformed"

    row["is_correct"] = is_correct(row["final_answer"], ground_truth)
    return _finalize(row, history, start)


def run_agent_experiment(
    limit: int | None = None,
    output_dir: str | Path = RESULTS_DIR,
    data_path: str | Path = DATA_PATH,
) -> pd.DataFrame:
    """Run the Self-Verification Agent on evaluation questions 6-100."""

    config = load_config()
    dataset = load_dataset(data_path)
    _, evaluation = split_dataset(dataset)

    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")
        evaluation = evaluation[:limit]

    if not evaluation:
        raise ValueError("No evaluation questions selected.")

    invalid_ids = [
        question_id
        for question_id, question in evaluation
        if not has_non_empty_options(question)
    ]
    templates = load_agent_templates()
    llm = get_llm(config)
    rows = [
        run_agent_question(question_id, question, llm, templates)
        for question_id, question in tqdm(evaluation, desc="Self-Verification Agent")
    ]
    dataframe = pd.DataFrame(rows, columns=AGENT_COLUMNS)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_csv = output_dir / "agent_results.csv"
    metadata_json = output_dir / "agent_metadata.json"
    dataframe.to_csv(results_csv, index=False, encoding="utf-8-sig")

    total = len(dataframe)
    correct_95 = int(dataframe["is_correct"].sum())
    valid = dataframe[~dataframe["question_id"].isin(invalid_ids)]
    correct_92 = int(valid["is_correct"].sum())
    valid_count = len(valid)

    status_counts = dataframe["status"].value_counts().to_dict()
    api_error_count = int(
        dataframe["status"].astype(str).str.contains("api_error").sum()
    )
    invalid_input_count = int((dataframe["status"] == "invalid_input").sum())
    revision_count = int((valid["revision_count"] > 0).sum())

    metadata = {
        "task": "Task 1 - Chinese Pharmacist Qualification Examination",
        "method": "Self-Verification Agent",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(data_path),
        "model": config.model,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "max_tokens": config.max_tokens,
        "total_question_count": total,
        "correct_95": correct_95,
        "accuracy_95": correct_95 / total,
        "valid_question_count": valid_count,
        "correct_92": correct_92,
        "accuracy_92": correct_92 / valid_count if valid_count else 0.0,
        "excluded_question_ids": invalid_ids,
        "exclusion_reason": "no non-empty options in the original dataset",
        "api_error_count": api_error_count,
        "invalid_input_count": invalid_input_count,
        "average_response_time": float(dataframe["response_time"].mean()),
        "average_llm_calls_per_question": float(dataframe["llm_call_count"].mean()),
        "revision_rate": revision_count / valid_count if valid_count else 0.0,
        "accept_rate": (
            int((valid["verifier_decision"] == "ACCEPT").sum()) / valid_count
            if valid_count
            else 0.0
        ),
        "revise_rate": (
            int((valid["verifier_decision"] == "REVISE").sum()) / valid_count
            if valid_count
            else 0.0
        ),
        "verifier_malformed_count": int(
            (dataframe["status"] == "verifier_malformed").sum()
        ),
        "rate_denominator": valid_count,
        "status_counts": status_counts,
        "results_csv": str(results_csv),
    }
    metadata_json.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return dataframe
