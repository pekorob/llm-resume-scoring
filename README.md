# LLM Resume Scoring — case study

At MSDIs (Saint Petersburg, 2025–2026) I built an LLM system that scores a resume
against a set of independent criteria. The code and prompts are proprietary; this
note describes the design and the evaluation approach.

## Problem

For each resume, produce a verdict on each of 14 independent criteria, with a reason
and an evidence quote from the text. The system must not invent facts that are not
in the resume, and each verdict must be explainable.

## Design

1. **Input** — resume text (PDF/DOCX extracted to text; OCR when needed).
2. **Structured output** — a Pydantic model per filter: verdict, confidence, an
   evidence quote and a short reason.
3. **Prompts** — one Jinja2 template per filter; criteria written explicitly so they
   can be reviewed and edited independently.
4. **Model** — a local Qwen model via HuggingFace transformers. No external API:
   runs are reproducible and the data stays on-premises.
5. **Validation** — schema validation, retries on invalid output, deterministic
   settings.
6. **Aggregation** — 14 per-filter verdicts are combined into a final score with a
   written reason for each filter.

Example schema (generic):

```python
from typing import Literal
from pydantic import BaseModel

class FilterVerdict(BaseModel):
    criterion: str
    verdict: Literal["yes", "no", "unknown"]
    confidence: float
    evidence_quote: str | None
    reason: str
```

## Evaluation

- Per-filter evaluation against a labelled sample: precision, recall and agreement
  with human labels, plus error analysis.
- A fixed business threshold for the final "flag" decision; calibration checked
  separately.
- Known failure modes: hallucinated evidence, overconfident wrong verdicts,
  inconsistent output formats — caught by schema validation and a small gold set.

## What I would improve next

- Ground every claim in the resume text: return character offsets for the quote and
  reject answers whose quote is not found in the source.
- Grow the gold set and report per-filter precision/recall with confidence intervals.
- Add an LLM-as-judge with an explicit rubric for the aggregate score, validated
  against human labels.
- Log every prompt/response pair with model version and seeds.

## Links

- Resume: https://github.com/pekorob/resume
