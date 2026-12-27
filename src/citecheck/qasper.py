"""Load QASPER JSON and map annotated evidence to stable paragraph IDs."""
import json
import re
from pathlib import Path
from typing import Any, Iterable

from .models import Paragraph, QasperPaper, Question

_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize whitespace only; retain wording and punctuation for evidence matching."""
    return _WHITESPACE.sub(" ", text).strip()


def _answer_payloads(qa: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    answers = qa.get("answers") or []
    return tuple(a.get("answer") or {} for a in answers if isinstance(a, dict))


def parse_paper(paper_id: str, raw: dict[str, Any]) -> QasperPaper:
    paragraphs: list[Paragraph] = []
    evidence_to_ids: dict[str, set[str]] = {}
    for section_index, section in enumerate(raw.get("full_text") or []):
        section_name = section.get("section_name") or ""
        for paragraph_index, text in enumerate(section.get("paragraphs") or []):
            if not isinstance(text, str) or not text.strip():
                continue
            chunk_id = f"{paper_id}_s{section_index}_p{paragraph_index}"
            paragraph = Paragraph(chunk_id, paper_id, section_index, paragraph_index, section_name, text)
            paragraphs.append(paragraph)
            evidence_to_ids.setdefault(normalize_text(text), set()).add(chunk_id)

    questions: list[Question] = []
    for qa in raw.get("qas") or []:
        if not isinstance(qa, dict):
            continue
        answers = _answer_payloads(qa)
        evidence_ids: set[str] = set()
        for answer in answers:
            for evidence in answer.get("evidence") or []:
                if isinstance(evidence, str):
                    evidence_ids.update(evidence_to_ids.get(normalize_text(evidence), set()))
        unanswerable_values = [bool(answer.get("unanswerable", False)) for answer in answers]
        answerable = bool(evidence_ids) or (bool(unanswerable_values) and not all(unanswerable_values))
        questions.append(Question(
            question_id=str(qa.get("question_id") or f"{paper_id}_q{len(questions)}"),
            paper_id=paper_id,
            text=str(qa.get("question") or ""),
            answerable=answerable,
            evidence_chunk_ids=frozenset(evidence_ids),
            answers=answers,
        ))

    gold_ids = {chunk_id for question in questions for chunk_id in question.evidence_chunk_ids}
    marked = tuple(
        Paragraph(p.chunk_id, p.paper_id, p.section_index, p.paragraph_index, p.section_name, p.text, p.chunk_id in gold_ids)
        for p in paragraphs
    )
    return QasperPaper(str(paper_id), str(raw.get("title") or ""), str(raw.get("abstract") or ""), marked, tuple(questions))


def load_qasper_json(path: str | Path) -> tuple[QasperPaper, ...]:
    """Read one official QASPER split JSON file (train, dev, or test)."""
    with Path(path).open("r", encoding="utf-8") as stream:
        raw = json.load(stream)
    if not isinstance(raw, dict):
        raise ValueError("QASPER split must be a JSON object keyed by paper ID")
    return tuple(parse_paper(str(paper_id), paper) for paper_id, paper in raw.items() if isinstance(paper, dict))


def corpus_from_papers(papers: Iterable[QasperPaper]) -> tuple[Paragraph, ...]:
    """Flatten paper paragraphs while preserving stable IDs and evidence labels."""
    return tuple(paragraph for paper in papers for paragraph in paper.paragraphs)
