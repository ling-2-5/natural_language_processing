"""Prompt construction for Zero-shot, Few-shot, and Chain-of-Thought."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
ZERO_SHOT_PROMPT_PATH = PROMPTS_DIR / "zero_shot.txt"
FEW_SHOT_PROMPT_PATH = PROMPTS_DIR / "few_shot.txt"
COT_PROMPT_PATH = PROMPTS_DIR / "cot.txt"
AGENT_SOLVER_PROMPT_PATH = PROMPTS_DIR / "agent_solver.txt"
AGENT_VERIFIER_PROMPT_PATH = PROMPTS_DIR / "agent_verifier.txt"
AGENT_REVISION_PROMPT_PATH = PROMPTS_DIR / "agent_revision.txt"


def load_template(path: str | Path = ZERO_SHOT_PROMPT_PATH) -> str:
    """Load a prompt template from disk."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


def format_options(option: Mapping[str, Any] | None) -> str:
    """Format non-empty options as one line per option, e.g. 'A. ...'."""

    if not option:
        return ""

    lines = []
    for letter, text in option.items():
        text = "" if text is None else str(text).strip()
        if text:
            lines.append(f"{letter}. {text}")
    return "\n".join(lines)


def _question_type(question: Mapping[str, Any]) -> str:
    return str(question.get("question_type", "")).strip() or "未提供"


def _question_text(question: Mapping[str, Any]) -> str:
    return str(question.get("question", "")).strip()


def format_example(index: int, question: Mapping[str, Any]) -> str:
    """Format one Few-shot demonstration without analysis or explanation."""

    return "\n".join(
        [
            f"Example {index}",
            f"Question type: {_question_type(question)}",
            "Question:",
            _question_text(question),
            "Options:",
            format_options(question.get("option")),
            f"Correct answer: {str(question.get('answer', '')).strip()}",
        ]
    )


def format_demonstrations(demonstrations: Sequence[Mapping[str, Any]]) -> str:
    """Format all Few-shot demonstrations."""

    return "\n\n".join(
        format_example(index, question)
        for index, question in enumerate(demonstrations, start=1)
    )


def build_prompt(question: Mapping[str, Any], template: str | None = None) -> str:
    """Build a Zero-shot prompt for a single question."""

    if template is None:
        template = load_template(ZERO_SHOT_PROMPT_PATH)

    return template.format(
        question_type=_question_type(question),
        question=_question_text(question),
        options=format_options(question.get("option")),
    )


def build_few_shot_prompt(
    question: Mapping[str, Any],
    demonstrations: Sequence[Mapping[str, Any]],
    template: str | None = None,
) -> str:
    """Build a Few-shot prompt using demonstration examples.

    Only question type, question text, options, and correct answers are used
    for demonstrations. Official analysis is never included.
    """

    if not demonstrations:
        raise ValueError("Few-shot prompting requires at least one demonstration example.")

    if template is None:
        template = load_template(FEW_SHOT_PROMPT_PATH)

    return template.format(
        examples=format_demonstrations(demonstrations),
        question_type=_question_type(question),
        question=_question_text(question),
        options=format_options(question.get("option")),
    )


def build_cot_prompt(question: Mapping[str, Any], template: str | None = None) -> str:
    """Build a Chain-of-Thought prompt for a single question."""

    if template is None:
        template = load_template(COT_PROMPT_PATH)

    return template.format(
        question_type=_question_type(question),
        question=_question_text(question),
        options=format_options(question.get("option")),
    )


def build_agent_solver_prompt(
    question: Mapping[str, Any], template: str | None = None
) -> str:
    """Build the Agent's initial solver prompt."""

    if template is None:
        template = load_template(AGENT_SOLVER_PROMPT_PATH)

    return template.format(
        question_type=_question_type(question),
        question=_question_text(question),
        options=format_options(question.get("option")),
    )


def build_agent_verifier_prompt(
    question: Mapping[str, Any],
    initial_answer: str,
    initial_explanation: str,
    template: str | None = None,
) -> str:
    """Build the independent verifier prompt without ground truth or analysis."""

    if template is None:
        template = load_template(AGENT_VERIFIER_PROMPT_PATH)

    return template.format(
        question_type=_question_type(question),
        question=_question_text(question),
        options=format_options(question.get("option")),
        initial_answer=initial_answer,
        initial_explanation=initial_explanation,
    )


def build_agent_revision_prompt(
    question: Mapping[str, Any],
    initial_answer: str,
    initial_explanation: str,
    feedback: str,
    template: str | None = None,
) -> str:
    """Build the solver revision prompt including verifier feedback."""

    if template is None:
        template = load_template(AGENT_REVISION_PROMPT_PATH)

    return template.format(
        question_type=_question_type(question),
        question=_question_text(question),
        options=format_options(question.get("option")),
        initial_answer=initial_answer,
        initial_explanation=initial_explanation,
        feedback=feedback,
    )
