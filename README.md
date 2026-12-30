# LLM resume scoring — case study and demo

At MSDIs (Saint Petersburg, 2025–2026) I built an LLM system that scores a resume
against a set of independent criteria. The production code, prompts and data are
proprietary; this repository is a **sanitized public demo** of the same
architecture on synthetic data.

## What is in this repo

| File | Purpose |
|---|---|
| `schema.py` | Pydantic models: one verdict per criterion, binary score (0/10), reason |
| `indexer.py` | Render a Jinja2 prompt per criterion → call the LLM → validate → aggregate |
| `llm.py` | Backends: deterministic `KeywordBackend` (no model needed) and optional `HuggingFaceBackend` |
| `criteria.json` | Three demo criteria with weights |
| `prompts/*/prompt.jinja2` | One prompt template per criterion |
| `data/gold.json` | Synthetic resumes with expected labels |
| `eval_demo.py` | Runs the pipeline and prints per-criterion accuracy |
| `tests/test_indexer.py` | Tests for validation, parsing, error handling, aggregation |

## Run it

```bash
pip install -r requirements.txt
python eval_demo.py              # keyword baseline, no model
pytest -q                        # 6 tests
```

With a local model:

```bash
python eval_demo.py --model Qwen/Qwen2.5-1.5B-Instruct
```

## Design

1. **Input** — resume text (PDF/DOCX extracted to text; OCR when needed).
2. **Structured output** — a Pydantic model per filter: verdict, confidence, an
   evidence quote and a short reason. Invalid scores (anything but 0/10) are
   rejected at validation time.
3. **Prompts** — one Jinja2 template per filter; criteria are written explicitly
   so they can be reviewed and edited independently.
4. **Model** — a local model (Qwen, QVikhr, ...) via HuggingFace transformers, or
   the deterministic keyword baseline for tests. Runs are reproducible and the
   data stays on-premises.
5. **Validation** — JSON extraction from noisy output, schema validation, and an
   error log for outputs that cannot be parsed; one bad answer does not abort the
   run.
6. **Aggregation** — weighted mean of the per-criterion verdicts.

Example schema (generic):

```python
from typing import Optional
from pydantic import BaseModel, field_validator

class FilterVerdict(BaseModel):
    criterion: str
    score: int
    reason: str = ""
    evidence: Optional[str] = None

    @field_validator("score")
    @classmethod
    def _score_is_binary(cls, value: int) -> int:
        if value not in (0, 10):
            raise ValueError("score must be 0 or 10")
        return value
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
