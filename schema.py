"""Data models for the resume-scoring demo.

These are generic versions of the Pydantic models used in the production
system: one verdict per criterion, with a short reason.
"""
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class FilterVerdict(BaseModel):
    """Verdict returned by the model for one criterion."""

    criterion: str
    score: int = Field(description="0 or 10")
    reason: str = ""
    evidence: Optional[str] = None

    @field_validator("score")
    @classmethod
    def _score_is_binary(cls, value: int) -> int:
        if value not in (0, 10):
            raise ValueError("score must be 0 or 10")
        return value


class Criterion(BaseModel):
    """One criterion a resume is scored against."""

    name: str
    requirements: list[str] = []
    weight: float = 1.0
