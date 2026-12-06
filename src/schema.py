"""Pydantic v2 data models shared across the VisForge pipeline."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class DomainType(str, Enum):
    CHART = "chart"
    GRAPH = "graph"
    DOCUMENT = "document"


class PerturbationType(str, Enum):
    CLEAN = "clean"
    DECEPTIVE_AXIS = "deceptive_axis"
    VISUAL_CLUTTER = "visual_clutter"
    LOW_CONTRAST_NOISE = "low_contrast_noise"
    ROTATION_SKEW = "rotation_skew"


class AnswerType(str, Enum):
    STRING = "string"
    NUMBER = "number"
    BOOLEAN = "boolean"


Difficulty = Literal["easy", "medium", "hard"]


class TaskItem(BaseModel):
    task_id: str
    group_id: str
    seed: int
    domain: DomainType
    sub_type: str
    difficulty: Difficulty
    perturbation: PerturbationType
    question: str
    ground_truth: str
    answer_type: AnswerType
    tolerance: float = 0.01
    image_path: str
    image_sha256: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    validation_passed: bool = False
    validation_notes: list[str] = Field(default_factory=list)


class EvalResult(BaseModel):
    task_id: str
    group_id: str
    domain: DomainType
    perturbation: PerturbationType
    difficulty: Difficulty
    provider: str
    model: str
    raw_response: str
    predicted_answer: Optional[str] = None
    ground_truth: str
    is_correct: bool
    latency_ms: float
    error: Optional[str] = None
