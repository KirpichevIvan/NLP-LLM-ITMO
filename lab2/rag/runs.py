"""Run and save baseline experiments independently of the demo CLI."""

import argparse
from hashlib import sha256
from pathlib import Path

from .basic import answer_question, search, vector_index
from .chunks import MODEL as ENCODER, REVISION
from .corpus import ROOT
from .grounding import CONTEXT_LIMIT, context_tokenizer
from .index import SELECTED_STRATEGY, TOP_K, embedding_model, read_json, write_json
from .llm import ENABLE_THINKING, MAX_OUTPUT, MODEL, TEMPERATURE, chat_model


EVALUATION = ROOT / "evaluation"
QUESTIONS = EVALUATION / "questions.json"
BASELINE = EVALUATION / "basic"


def run_questions(llm):
    vector_index()
    tokenizer = context_tokenizer()
    embedding_model()
    results = []
    for q in read_json(QUESTIONS):
        record = answer_question(q["question"], search, llm, tokenizer)
        results.append({"id": q["id"], **record})
        print(f"{q['id']}: {record['validation']}", flush=True)
    return {
        "mode": "generation" if llm is not None else "retrieval_only",
        "model": MODEL, "encoder": ENCODER, "encoder_revision": REVISION,
        "strategy": SELECTED_STRATEGY, "k": TOP_K, "temperature": TEMPERATURE,
        "enable_thinking": ENABLE_THINKING, "max_output_tokens": MAX_OUTPUT,
        "context_limit_e5": CONTEXT_LIMIT,
        "questions_sha256": sha256(QUESTIONS.read_bytes()).hexdigest(), "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("probe", "retrieve", "run"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "probe":
        try:
            chat_model().bind(max_tokens=8, timeout=12).invoke("Ответь одним словом: ОК.")
        except Exception as error:
            parser.exit(1, f"API probe failed: {type(error).__name__}\n")
        print("API probe succeeded")
        return

    target = args.output or BASELINE / ("final/generation.json" if args.command == "run" else "retrieval_only.json")
    if target.exists():
        parser.error(f"{target} already exists. Use --output to save a new run.")
    try:
        llm = chat_model() if args.command == "run" else None
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    write_json(target, run_questions(llm))


if __name__ == "__main__":
    main()
