"""LLM backends for the demo.

StubBackend is deterministic and needs no model — it lets the whole pipeline
(rendering, parsing, validation, aggregation) run in tests and CI.

HuggingFaceBackend runs a local model (Qwen, QVikhr, ...). It is optional and
imports torch/transformers lazily.
"""
from __future__ import annotations

import json
import re
from typing import Protocol


class LLM(Protocol):
    def generate(self, prompt: str, max_new_tokens: int = 200) -> str: ...


class KeywordBackend:
    """Toy baseline: scores 10 if any requirement keyword occurs in the resume text."""

    def generate(self, prompt: str, max_new_tokens: int = 200) -> str:
        criterion = _field(prompt, "Criterion") or "unknown"
        requirements = _field(prompt, "Requirements") or ""
        resume = prompt.split("Resume:", 1)[-1].lower()
        keywords = [w.strip().lower() for w in requirements.split(",") if w.strip()]
        hit = any(k in resume for k in keywords)
        return json.dumps(
            {
                "criterion": criterion,
                "score": 10 if hit else 0,
                "reason": f"keyword hit: {hit}",
            },
            ensure_ascii=False,
        )


class HuggingFaceBackend:
    """Local HF model. Requires torch and transformers."""

    def __init__(self, model_name: str, device: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        self.pipe = pipeline(
            "text-generation",
            model=AutoModelForCausalLM.from_pretrained(model_name),
            tokenizer=AutoTokenizer.from_pretrained(model_name),
            device_map=device,
        )

    def generate(self, prompt: str, max_new_tokens: int = 200) -> str:
        out = self.pipe(prompt, max_new_tokens=max_new_tokens, do_sample=False)
        return out[0]["generated_text"][len(prompt):].strip()


def _field(prompt: str, name: str) -> str | None:
    match = re.search(rf"^{name}:\s*(.+)$", prompt, flags=re.MULTILINE)
    return match.group(1).strip() if match else None
