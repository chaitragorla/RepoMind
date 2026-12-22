"""LLM-as-judge scoring for grounded repository answers."""

import json
import logging
import re
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

from app.evaluation.metrics import ExpectedLabel
from app.services.gemini_client import LLMResult, LLMUsage

logger = logging.getLogger(__name__)


class UsageAwareLLM(Protocol):
    """Minimal protocol for judge calls that can report token usage."""

    def generate_with_usage(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> LLMResult:
        ...

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        ...


@dataclass(frozen=True)
class JudgeResult:
    score: Optional[float]
    rationale: str
    usage: LLMUsage = LLMUsage()
    error: Optional[str] = None


JUDGE_SYSTEM_INSTRUCTION = """You are a strict evaluation judge for a codebase Q&A assistant.

Score the assistant answer from 0.0 to 1.0:
- 1.0: correct, grounded in the expected evidence, and answers the question.
- 0.5: partially correct or missing an important required point.
- 0.0: wrong, hallucinated, irrelevant, or refuses/abstains on an answerable question.

Rules:
- Judge correctness against the EXPECTED EVIDENCE and REQUIRED POINTS, not wording.
- Do not reward confident wrong file paths, symbol names, or line numbers.
- If the answer abstains on an answerable question, score 0.0.
- Output ONLY a JSON object: {"score": 0.0, "rationale": "short reason"}."""


def _label_line(label: ExpectedLabel) -> str:
    if label.start_line is not None and label.end_line is not None:
        return f"{label.file_path}:{label.start_line}-{label.end_line}"
    return label.file_path


def _format_expected(labels: Sequence[ExpectedLabel]) -> str:
    if not labels:
        return "(none provided)"
    lines = []
    for label in labels:
        symbol = label.symbol_name
        if label.parent_class:
            symbol = f"{label.parent_class}.{symbol}"
        stype = f"{label.symbol_type} " if label.symbol_type else ""
        lines.append(f"- {stype}{symbol} @ {_label_line(label)}")
    return "\n".join(lines)


def _extract_json_object(text: str) -> dict[str, object]:
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    raise ValueError("Judge did not return a JSON object.")


def judge_answer(
    llm: UsageAwareLLM,
    *,
    question: str,
    answer_text: str,
    expected_labels: Sequence[ExpectedLabel],
    answer_points: Sequence[str] = (),
    abstained: bool = False,
) -> JudgeResult:
    """Score one answer with a strict JSON rubric. Returns error instead of raising."""
    points = "\n".join(f"- {point}" for point in answer_points) or "(none provided)"
    prompt = (
        f"QUESTION:\n{question}\n\n"
        f"EXPECTED EVIDENCE:\n{_format_expected(expected_labels)}\n\n"
        f"REQUIRED POINTS:\n{points}\n\n"
        f"ASSISTANT ANSWER (abstained={abstained}):\n{answer_text}\n\n"
        "Return the JSON score now."
    )
    try:
        result = llm.generate_with_usage(
            system_instruction=JUDGE_SYSTEM_INSTRUCTION,
            user_prompt=prompt,
            temperature=0.0,
        )
        payload = _extract_json_object(result.text)
        raw_score = payload.get("score")
        score = float(raw_score) if isinstance(raw_score, (int, float)) else None
        if score is None:
            raise ValueError("Judge JSON missing numeric 'score'.")
        score = max(0.0, min(1.0, score))
        rationale = str(payload.get("rationale", "")).strip()
        return JudgeResult(score=score, rationale=rationale, usage=result.usage)
    except Exception as exc:  # noqa: BLE001 - evaluation must record judge failures
        logger.warning("Answer judge failed: %s", exc)
        try:
            text = llm.generate(
                system_instruction=JUDGE_SYSTEM_INSTRUCTION,
                user_prompt=prompt,
                temperature=0.0,
            )
            payload = _extract_json_object(text)
            raw_score = payload.get("score")
            score = float(raw_score) if isinstance(raw_score, (int, float)) else None
            if score is None:
                raise ValueError("Judge JSON missing numeric 'score'.")
            return JudgeResult(
                score=max(0.0, min(1.0, score)),
                rationale=str(payload.get("rationale", "")).strip(),
            )
        except Exception as fallback_exc:  # noqa: BLE001
            return JudgeResult(
                score=None,
                rationale="",
                error=f"{type(exc).__name__}: {exc}; fallback: {type(fallback_exc).__name__}: {fallback_exc}",
            )
