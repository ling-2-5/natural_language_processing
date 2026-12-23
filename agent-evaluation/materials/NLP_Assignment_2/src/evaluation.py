"""Answer extraction, correctness checking, and accuracy calculation."""

from __future__ import annotations

import re

VALID_LETTERS = "ABCDE"

_SEPARATOR_CHARS = set(" \t\r\n,，、;；/|.。:：-—–()（）[]【】{}<>*#`")
_ANSWER_ONLY_CHARS = set("ABCDEabcde") | _SEPARATOR_CHARS

# A response that is just one letter, optionally followed by punctuation.
_SINGLE_LETTER = re.compile(r"^\s*([A-Ea-e])\s*[.。、,，:：)）]?\s*$")

# Chain-of-Thought final answer marker. The last occurrence wins.
_FINAL_ANSWER_MARKER = re.compile(
    r"(?:final\s+answer|最终答案)\s*\**\s*[:：]?\s*\**\s*", re.IGNORECASE
)

# Strong answer markers are preferred over weak option references.
_STRONG_CHINESE_MARKER = re.compile(r"(?:正确答案|答案|正确选项)\s*[:：是为]?\s*")
_STRONG_ENGLISH_MARKER = re.compile(r"answer\s*(?:is)?\s*[:：]?\s*", re.IGNORECASE)
_WEAK_CHINESE_MARKER = re.compile(r"(?:选项|选)\s*[:：是为]?\s*")

# Uppercase standalone letters, not part of a larger Latin word.
_STANDALONE_LETTERS = re.compile(r"(?<![A-Za-z0-9])([A-E])(?![A-Za-z0-9])")


def _parse_letter_sequence_with_end(text: str) -> tuple[str, int]:
    """Parse a leading sequence of answer letters and return ``(answer, end)``."""

    letters: list[str] = []
    index = 0
    length = len(text)

    while index < length and text[index] in _SEPARATOR_CHARS:
        index += 1

    while index < length:
        char = text[index]
        if char in "ABCDE":
            # Do not treat the start of an English word such as "Answer" as
            # an answer letter.
            if (
                index + 1 < length
                and text[index + 1].isascii()
                and text[index + 1].islower()
            ):
                break
            letters.append(char)
            index += 1
        elif char in "abcde":
            # A lowercase letter must be a standalone token, otherwise it is
            # part of an English word such as "because".
            if index + 1 < length and text[index + 1].isascii() and text[index + 1].isalpha():
                break
            letters.append(char.upper())
            index += 1
        else:
            break

        while index < length and text[index] in _SEPARATOR_CHARS:
            index += 1

    return "".join(sorted(set(letters))), index


def _parse_letter_sequence(text: str) -> str:
    """Parse a leading sequence of answer letters.

    Supports forms such as ``BCDE``, ``B, C, D, E``, ``B、C、D、E`` and
    ``B C D E``. Parsing stops at the first unrelated character, so text such
    as ``B because ...`` only yields ``B``. The result is a sorted, unique
    uppercase letter string, or an empty string when no letters are found.
    """

    return _parse_letter_sequence_with_end(text)[0]


def _parse_after_last_valid_marker(text: str, marker: re.Pattern[str]) -> str:
    """Try every marker occurrence from last to first and return the first answer."""

    for match in reversed(list(marker.finditer(text))):
        parsed = _parse_letter_sequence(text[match.end():])
        if parsed:
            return parsed
    return ""


def extract_answer(response: str) -> str:
    """Extract one or more answer letters (A-E) from a model response.

    Supports both single-choice answers (e.g. ``B``) and multiple-choice
    answers (e.g. ``BCDE``, ``B, C, D, E``, ``答案是 B、C、D、E``).

    Returns an empty string when no reliable answer can be determined.
    """

    if not response:
        return ""

    text = response.strip()
    if not text:
        return ""

    match = _SINGLE_LETTER.match(text)
    if match:
        return match.group(1).upper()

    if all(char in _ANSWER_ONLY_CHARS for char in text):
        parsed = _parse_letter_sequence(text)
        if parsed:
            return parsed

    final_markers = list(_FINAL_ANSWER_MARKER.finditer(text))
    if final_markers:
        parsed = _parse_letter_sequence(text[final_markers[-1].end():])
        if parsed:
            return parsed

    for marker in (_STRONG_CHINESE_MARKER, _STRONG_ENGLISH_MARKER):
        parsed = _parse_after_last_valid_marker(text, marker)
        if parsed:
            return parsed

    parsed = _parse_after_last_valid_marker(text, _WEAK_CHINESE_MARKER)
    if parsed:
        return parsed

    # A leading answer followed by a non-English explanation, e.g.
    # "B, C, D, E。理由见解析。". Reject cases where the remainder starts with
    # an English word, which usually indicates an ambiguous explanation.
    parsed, end = _parse_letter_sequence_with_end(text)
    if parsed:
        remainder = text[end:].lstrip()
        starts_with_english = bool(remainder) and remainder[0].isascii() and remainder[0].isalpha()
        has_more_letters = bool(_STANDALONE_LETTERS.search(remainder))
        if not starts_with_english and not has_more_letters:
            return parsed

    letters = _STANDALONE_LETTERS.findall(text)
    if letters and len(set(letters)) == 1:
        return letters[0]

    # No answer, or multiple different unexplained letters: ambiguous.
    return ""


def normalize_answer(answer: object) -> str:
    """Normalize an answer to a sorted, unique uppercase letter string."""

    text = str(answer).strip()
    if not text:
        return ""
    return extract_answer(text)


def is_correct(predicted: str, ground_truth: object) -> bool:
    """Return True only when a non-empty prediction matches the ground truth."""

    predicted_answer = normalize_answer(predicted)
    truth = normalize_answer(ground_truth)
    return bool(predicted_answer) and bool(truth) and predicted_answer == truth


def calculate_accuracy(correct: int, total: int) -> float:
    """Calculate accuracy as a fraction between 0 and 1."""

    if total <= 0:
        return 0.0
    return correct / total
