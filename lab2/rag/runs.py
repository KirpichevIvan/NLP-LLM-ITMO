"""Run and save control-set experiments independently of the demo CLI."""

import argparse
from hashlib import sha256
from pathlib import Path

from .basic import answer_question, search
from .chunks import MODEL as ENCODER, REVISION
from .corpus import DATA, ROOT
from .grounding import CONTEXT_LIMIT, context_tokenizer
from .index import SELECTED_STRATEGY, TOP_K, embedding_model, read_json, vector_index, write_json
from .llm import ENABLE_THINKING, MAX_OUTPUT, MODEL, TEMPERATURE, chat_model


EVALUATION = ROOT / "evaluation"
QUESTIONS = EVALUATION / "questions.json"
BASELINE = EVALUATION / "basic"
AGENT = EVALUATION / "agent"


def experiment_settings():
    return {
        "model": MODEL, "encoder": ENCODER, "encoder_revision": REVISION,
        "strategy": SELECTED_STRATEGY, "k": TOP_K, "temperature": TEMPERATURE,
        "enable_thinking": ENABLE_THINKING, "max_output_tokens": MAX_OUTPUT,
        "context_limit_e5": CONTEXT_LIMIT,
        "questions_sha256": sha256(QUESTIONS.read_bytes()).hexdigest(),
    }


def input_checksums():
    paths = [QUESTIONS, DATA / "sources.json"]
    for folder in ("raw_html", "corpus", "chunks", "indexes"):
        paths.extend(path for path in (DATA / folder).rglob("*") if path.is_file())
    return {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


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
        **experiment_settings(), "results": results,
    }


def run_agent_questions(llm, target):
    from .agent import MAX_SEARCH_ITERATIONS, MAX_TOOL_CALLS, _stored_chunks, answer_with_agent
    from .tools import _chunk_locations, _fulltext_index

    settings = experiment_settings()
    baseline = read_json(BASELINE / "final/generation.json")
    questions = read_json(QUESTIONS)
    if any(baseline[key] != value for key, value in settings.items()) or [
        (row["id"], row["question"]) for row in baseline["results"]
    ] != [(q["id"], q["question"]) for q in questions]:
        raise ValueError("The fixed baseline and agent settings or questions differ.")
    checksums = input_checksums()
    tokenizer = context_tokenizer()
    embedding_model()
    vector_index()
    _fulltext_index()
    _chunk_locations()
    _stored_chunks()

    run = {
        "mode": "agent", **settings, "max_search_iterations": MAX_SEARCH_ITERATIONS,
        "max_tool_calls": MAX_TOOL_CALLS, "input_sha256": checksums,
        "complete": False, "results": [],
    }
    for q in questions:
        record = answer_with_agent(q["question"], llm, tokenizer)
        run["results"].append({"id": q["id"], **record})
        write_json(target, run)
        print(f"{q['id']}: {record['stop_reason']}; {record['final']['validation']}", flush=True)
    if input_checksums() != checksums:
        raise ValueError("Experiment inputs changed during the run.")
    run["complete"] = True
    write_json(target, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("probe", "retrieve", "run", "agent"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "probe":
        try:
            chat_model().bind(max_tokens=8, timeout=12).invoke("Ответь одним словом: ОК.")
        except Exception as error:
            parser.exit(1, f"API probe failed: {type(error).__name__}\n")
        print("API probe succeeded")
        return

    defaults = {"agent": AGENT / "final/generation.json", "run": BASELINE / "final/generation.json",
                "retrieve": BASELINE / "retrieval_only.json"}
    target = args.output or defaults[args.command]
    if target.exists():
        parser.error(f"{target} already exists. Use --output to save a new run.")
    try:
        llm = chat_model() if args.command in {"run", "agent"} else None
        if args.command == "agent":
            run_agent_questions(llm, target)
            return
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    write_json(target, run_questions(llm))


if __name__ == "__main__":
    main()
