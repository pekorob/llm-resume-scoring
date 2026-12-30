import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from indexer import ResumeIndexer
from llm import KeywordBackend
from schema import Criterion, FilterVerdict

HERE = Path(__file__).parent.parent


@pytest.fixture
def criteria():
    return [Criterion(**c) for c in json.loads((HERE / "criteria.json").read_text())]


def test_verdict_score_must_be_0_or_10():
    assert FilterVerdict(criterion="python", score=10).score == 10
    with pytest.raises(ValidationError):
        FilterVerdict(criterion="python", score=5)


def test_extract_json_from_noisy_output():
    raw = 'some text {"criterion": "python", "score": 0, "reason": "no"} tail'
    assert ResumeIndexer.extract_json(raw)["score"] == 0


def test_extract_json_raises_without_json():
    with pytest.raises(ValueError):
        ResumeIndexer.extract_json("no json here")


def test_indexer_renders_prompt_and_scores(criteria):
    indexer = ResumeIndexer(KeywordBackend(), HERE / "prompts")
    verdicts = indexer.evaluate(criteria, "ML engineer, Python, pandas, PyTorch, production.")
    assert len(verdicts) == len(criteria)
    assert all(v.score == 10 for v in verdicts)
    assert not indexer.errors


def test_invalid_model_output_is_recorded_not_raised(criteria):
    class BadLLM:
        def generate(self, prompt, max_new_tokens=200):
            return "I cannot answer"

    indexer = ResumeIndexer(BadLLM(), HERE / "prompts")
    verdicts = indexer.evaluate(criteria, "anything")
    assert verdicts == []
    assert len(indexer.errors) == len(criteria)


def test_aggregate_uses_weights(criteria):
    verdicts = [
        FilterVerdict(criterion="python", score=10),
        FilterVerdict(criterion="ml", score=0),
        FilterVerdict(criterion="production", score=10),
    ]
    result = ResumeIndexer.aggregate(verdicts, criteria)
    # (10*1 + 0*1 + 10*1.5) / 3.5
    assert result["score"] == pytest.approx(25 / 3.5)
