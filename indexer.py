"""Resume indexer: render a prompt per criterion, call the LLM, validate, aggregate."""
from __future__ import annotations

import json
import re
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic import ValidationError

from llm import LLM
from schema import Criterion, FilterVerdict


class ResumeIndexer:
    """Scores a resume against a list of criteria."""

    def __init__(self, llm: LLM, prompts_dir: str | Path):
        self.llm = llm
        self.env = Environment(
            loader=FileSystemLoader(str(prompts_dir)),
            autoescape=select_autoescape([]),
        )
        self.errors: list[dict] = []

    def render(self, criterion: Criterion, resume: str) -> str:
        template = self.env.get_template(f"{criterion.name}/prompt.jinja2")
        return template.render(
            criterion=criterion.name,
            requirements=criterion.requirements,
            resume=resume,
        )

    @staticmethod
    def extract_json(text: str) -> dict:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("no JSON object in model output")
        return json.loads(match.group(0))

    def evaluate(self, criteria: list[Criterion], resume: str) -> list[FilterVerdict]:
        verdicts: list[FilterVerdict] = []
        self.errors = []
        for criterion in criteria:
            prompt = self.render(criterion, resume)
            raw = self.llm.generate(prompt)
            try:
                data = self.extract_json(raw)
                data["criterion"] = criterion.name
                verdicts.append(FilterVerdict(**data))
            except (ValueError, TypeError, ValidationError) as exc:
                self.errors.append(
                    {"criterion": criterion.name, "error": str(exc), "raw": raw[:200]}
                )
        return verdicts

    @staticmethod
    def aggregate(verdicts: list[FilterVerdict], criteria: list[Criterion]) -> dict:
        weights = {c.name: c.weight for c in criteria}
        total = sum(weights.get(v.criterion, 1.0) for v in verdicts)
        if not total:
            return {"score": 0.0, "n": 0}
        weighted = sum(v.score * weights.get(v.criterion, 1.0) for v in verdicts)
        return {"score": weighted / total, "n": len(verdicts)}
