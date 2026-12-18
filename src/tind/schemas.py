"""Pydantic models for the intermediate JSONL files (CLAUDE.md §5)."""

from datetime import date
from typing import Literal

from pydantic import BaseModel


class Unit(BaseModel):
    unit_id: str
    legislature: int
    year: int
    date: date
    sitting: int
    agenda_item_id: str
    agenda_item: str
    phase: str | None
    speaker: str
    speaker_id: int
    group: str | None
    government_role: str | None
    n_turns: int
    text: str


class Topic(BaseModel):
    topic: str
    stance: Literal["in_favor", "against", "neutral", "unknown"] | None = None


class Annotation(BaseModel):
    unit_id: str
    annotator: str
    status: Literal["annotated", "no_topic", "missing"]
    topics: list[Topic]
    other_topics: bool | None
    notes: str | None


class LabelInfo(BaseModel):
    """One taxonomy label with its description and, for EuroVoc, its microthesaurus and domain."""

    label: str
    score: float
    description: str
    mt_label: str | None = None
    mt_description: str | None = None
    do_label: str | None = None
    do_description: str | None = None


class TaxonomyLabels(BaseModel):
    unit_id: str
    taxonomy: Literal["cap", "eurovoc"]
    model: str
    labels: list[tuple[str, float]]  # (label, score), sorted by score; all labels returned, not thresholded
    details: list[LabelInfo] = []    # same order as labels
    status: Literal["ok", "error"] = "ok"
    error: str | None = None


class Prediction(BaseModel):
    unit_id: str
    run_id: str
    model: str
    condition: Literal["none", "cap", "eurovoc", "both"]
    sample_idx: int
    topics: list[str]
    status: Literal["ok", "invalid_json", "error"]
    raw_output: str
    prompt_hash: str


PairSource = Literal["aligned", "same_agenda", "lexical_neighbor", "same_cap", "random"]


class Pair(BaseModel):
    pair_id: str
    topic_a: str
    topic_b: str
    source: PairSource
    unit_a: str
    unit_b: str
    annotator_a: str
    annotator_b: str


class EquivalenceLabel(BaseModel):
    pair_id: str
    annotator: str
    label: Literal["EQ", "A_IN_B", "B_IN_A", "UNRELATED"] | None
    score: float | None
    context_consulted: bool | None = None
    obsolete: bool = False
