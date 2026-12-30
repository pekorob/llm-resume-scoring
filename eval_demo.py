"""Run the demo pipeline on the synthetic gold set and print per-criterion accuracy.

Usage:
    python eval_demo.py                      # keyword baseline, no model needed
    python eval_demo.py --model Qwen/Qwen2.5-1.5B-Instruct   # local HF model
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from indexer import ResumeIndexer
from llm import HuggingFaceBackend, KeywordBackend
from schema import Criterion

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="local HF model name")
    args = parser.parse_args()

    criteria = [Criterion(**c) for c in json.loads((HERE / "criteria.json").read_text())]
    gold = json.loads((HERE / "data" / "gold.json").read_text())["resumes"]

    backend = HuggingFaceBackend(args.model) if args.model else KeywordBackend()
    indexer = ResumeIndexer(backend, HERE / "prompts")

    hits: dict[str, int] = {c.name: 0 for c in criteria}
    total = 0
    for resume in gold:
        verdicts = indexer.evaluate(criteria, resume["text"])
        total += 1
        for v in verdicts:
            expected = resume["labels"].get(v.criterion)
            if expected is not None and v.score == expected:
                hits[v.criterion] += 1

    print(f"backend: {args.model or 'keyword baseline'}  (resumes: {total})")
    for c in criteria:
        print(f"  {c.name:<12} accuracy: {hits[c.name]}/{total}")
    if indexer.errors:
        print("errors:", indexer.errors)


if __name__ == "__main__":
    main()
