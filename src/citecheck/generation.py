"""Prompt construction and citation validation for evidence-grounded answers."""
from dataclasses import dataclass
import json
import re
from typing import Sequence

from .models import Paragraph


@dataclass(frozen=True)
class CitedClaim:
    text: str
    citations: tuple[str, ...]


@dataclass(frozen=True)
class CitedAnswer:
    claims: tuple[CitedClaim, ...]
    abstained: bool = False
    reason: str = ""

    @property
    def text(self) -> str:
        return "\n".join(
            f"{claim.text} " + " ".join(f"[{citation}]" for citation in claim.citations)
            for claim in self.claims
        )


def build_prompt(question: str, passages: Sequence[Paragraph]) -> str:
    """Create a strict JSON-only prompt with stable paragraph IDs as citation keys."""
    if not question.strip():
        raise ValueError("question must not be empty")
    if not passages:
        raise ValueError("at least one retrieved passage is required")
    blocks = []
    for passage in passages:
        section = passage.section_name.strip() or "Unlabeled section"
        blocks.append(f"[{passage.chunk_id}] Section: {section}\n{passage.text.strip()}")
    evidence = "\n\n".join(blocks)
    return f"""/no_think
You answer questions about a scientific paper using only the evidence passages below.
Write at most two concise factual claims, each no longer than 35 words. Every factual claim must cite one or more passage IDs exactly as shown. Keep the reason under 15 words.
If the passages do not support an answer, return an empty claims array, set abstained to true, and give a brief reason.
Return only one valid JSON object. Do not use markdown or add text outside the JSON.
Required shape: {{\"claims\":[{{\"text\":\"claim text\",\"citations\":[\"passage_id\"]}}],\"abstained\":false,\"reason\":\"\"}}

Question: {question.strip()}

Evidence passages:
{evidence}

JSON answer:"""


def parse_cited_answer(raw: str, allowed_ids: set[str]) -> CitedAnswer:
    """Parse a model response and reject missing or invented citations."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    start = cleaned.find("{")
    if start < 0:
        raise ValueError("model response did not contain a JSON object")
    try:
        payload, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    except json.JSONDecodeError as exc:
        raise ValueError(f"model returned invalid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("claims"), list):
        raise ValueError("JSON must contain a claims list")
    abstained = bool(payload.get("abstained", False))
    claims: list[CitedClaim] = []
    for item in payload["claims"]:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ValueError("each claim must contain string text and citations")
        citations = item.get("citations")
        if not isinstance(citations, list) or not all(isinstance(cid, str) for cid in citations):
            raise ValueError("each claim must contain a citations list of passage IDs")
        if not item["text"].strip() or not citations:
            raise ValueError("each non-abstained claim needs text and at least one citation")
        unknown = set(citations) - allowed_ids
        if unknown:
            raise ValueError(f"model cited passage IDs it was not given: {sorted(unknown)}")
        claims.append(CitedClaim(item["text"].strip(), tuple(dict.fromkeys(citations))))
    if not claims and not abstained:
        raise ValueError("empty claims must be marked abstained")
    return CitedAnswer(tuple(claims), abstained, str(payload.get("reason") or ""))

