"""Small, typed records used by the Week 1 data and retrieval pipeline."""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Paragraph:
    chunk_id: str
    paper_id: str
    section_index: int
    paragraph_index: int
    section_name: str
    text: str
    is_gold_evidence: bool = False


@dataclass(frozen=True)
class Question:
    question_id: str
    paper_id: str
    text: str
    answerable: bool
    evidence_chunk_ids: frozenset[str]
    answers: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class QasperPaper:
    paper_id: str
    title: str
    abstract: str
    paragraphs: tuple[Paragraph, ...]
    questions: tuple[Question, ...]
