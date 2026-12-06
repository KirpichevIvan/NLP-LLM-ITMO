"""One vector retrieval and one LLM call for a PostgreSQL question."""

import argparse
from functools import lru_cache
import json
from time import perf_counter

from .grounding import build_context, context_tokenizer, failure, generate_answer
from .index import SELECTED_STRATEGY, TOP_K, load_vectors, vector_search
from .llm import chat_model


@lru_cache(maxsize=1)
def vector_index():
    return load_vectors(SELECTED_STRATEGY)


def answer_question(question, search, llm, tokenizer):
    started = perf_counter()
    record = {
        "question": question, "retrieved": [], "context_ids": [], "context_tokens_e5": 0,
        "raw_output": None, "answer": None, "validation": None, "sources": [],
        "retrieval_seconds": 0.0, "generation_seconds": 0.0, "llm_calls": 0,
        "usage": None, "finish_reason": None, "error": None,
    }
    try:
        hits = search(question)
        record["retrieval_seconds"] = perf_counter() - started
        record["retrieved"] = [{key: value for key, value in hit.items() if key != "text"} for hit in hits]
        if not hits:
            return failure(record, "empty_retrieval", "Поиск не вернул фрагментов")
        context, size, included = build_context(hits, tokenizer)
        if not included:
            return failure(record, "context_error", "Ни один фрагмент не помещается в бюджет")
        record["context_ids"] = [hit["chunk_id"] for hit in included]
        record["context_tokens_e5"] = size
        if llm is not None:
            record.update(generate_answer(llm, question, context, included))
        else:
            record["validation"] = "not_run"
        return record
    finally:
        record["total_seconds"] = perf_counter() - started


def search(question):
    return vector_search(vector_index(), question, k=TOP_K)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("ask",))
    parser.add_argument("question")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("Вопрос не может быть пустым")
    try:
        llm = chat_model()
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    result = answer_question(args.question, search, llm, context_tokenizer())
    fields = ("answer", "sources", "validation", "error", "finish_reason")
    print(json.dumps({key: result[key] for key in fields}, ensure_ascii=False, indent=2))
    if result["error"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
