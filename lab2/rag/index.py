"""Build and query the saved vector and BM25 indexes for lab 2."""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .chunks import MODEL, OUTPUT, REVISION, STRATEGIES, verify_lookup
from .corpus import DATA, ROOT


INDEXES = DATA / "indexes"
RETRIEVAL = ROOT / "evaluation" / "chunking"
QUESTIONS = RETRIEVAL / "probe_questions.json"
RESULTS = RETRIEVAL / "probe_results.json"
REVIEW = RETRIEVAL / "probe_review.json"
TOP_K = 5
DIMENSION = 384
SELECTED_STRATEGY = "structural"
TERMS = re.compile(r"\w+(?:-\w+)*")
MARKDOWN_URL = re.compile(r'\]\(https?://[^\n()]+\)')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_chunks(strategy):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")
    content = (OUTPUT / f"{strategy}.jsonl").read_bytes()
    chunks = [json.loads(line) for line in content.splitlines()]
    ids = {chunk["chunk_id"] for chunk in chunks}
    if not chunks or len(ids) != len(chunks):
        raise ValueError(f"{strategy}: empty chunk set or duplicate IDs")
    return chunks, {
        "chunk_ids": [chunk["chunk_id"] for chunk in chunks],
        "chunks_sha256": sha256(content).hexdigest(),
    }


@lru_cache(maxsize=1)
def embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL, revision=REVISION, device="cpu", trust_remote_code=False)


def encode(items, prefix):
    """Check exact prefixed lengths before running the model."""
    model = embedding_model()
    inputs = [f"{prefix}: {text.strip()}" for _, text in items]
    lengths = model.tokenizer(
        inputs, add_special_tokens=True, truncation=False, padding=False, verbose=False,
        return_length=True,
    )["length"]
    limit = model.max_seq_length
    for (label, _), length in zip(items, lengths, strict=True):
        if length > limit:
            raise ValueError(f"{label}: {length} tokens including prefix and special tokens, model limit {limit}")
    vectors = model.encode(
        inputs, prompt="", batch_size=16, normalize_embeddings=True, precision="float32",
        convert_to_numpy=True, show_progress_bar=False,
    )
    validate_matrix(vectors, len(inputs))
    return vectors, int(max(lengths))


def validate_matrix(matrix, rows):
    if matrix.shape != (rows, DIMENSION) or matrix.dtype != np.float32:
        raise ValueError(f"Expected float32 {rows} × {DIMENSION}, got {matrix.dtype} {matrix.shape}")
    if not np.isfinite(matrix).all() or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("Invalid, zero or non-normalized embeddings")


def build_vectors():
    INDEXES.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for strategy in STRATEGIES:
        chunks, alignment = load_chunks(strategy)
        matrix, max_input = encode([(c["chunk_id"], c["text"]) for c in chunks], "passage")
        path = INDEXES / f"{strategy}.npy"
        np.save(path, matrix, allow_pickle=False)
        metadata[strategy] = {
            **alignment,
            "matrix_sha256": sha256(path.read_bytes()).hexdigest(),
            "max_input_tokens": max_input,
        }
        print(f"{strategy}: {matrix.shape}, max input {max_input} tokens")
    write_json(INDEXES / "vectors.json", {"model": MODEL, "revision": REVISION, "indexes": metadata})


def load_vectors(strategy):
    chunks, alignment = load_chunks(strategy)
    metadata = read_json(INDEXES / "vectors.json")
    if (metadata["model"], metadata["revision"]) != (MODEL, REVISION):
        raise ValueError("Saved vector model or revision differs")
    entry = metadata["indexes"][strategy]
    path = INDEXES / f"{strategy}.npy"
    if (any(entry[key] != value for key, value in alignment.items())
            or entry["matrix_sha256"] != sha256(path.read_bytes()).hexdigest()):
        raise ValueError(f"{strategy}: vectors do not match the saved index or chunks; rebuild vectors")
    matrix = np.load(path, allow_pickle=False)
    validate_matrix(matrix, len(chunks))
    return matrix, chunks


@lru_cache(maxsize=1)
def vector_index():
    return load_vectors(SELECTED_STRATEGY)


def ranked_results(scores, chunks, k, candidates=None):
    if k < 1:
        raise ValueError("k must be positive")
    if candidates is None:
        candidates = np.arange(len(chunks))
    order = candidates[np.argsort(-scores[candidates], kind="stable")[:k]]
    return [{**chunks[i], "score": float(scores[i])} for i in order]


def vector_search(index, query, k=TOP_K):
    """Search a loaded vector index. The model is reused within the process."""
    if not query.strip():
        return []
    matrix, chunks = index
    vectors, _ = encode([("query", query)], "query")
    return ranked_results(matrix @ vectors[0], chunks, k)


def search_terms(text):
    text = MARKDOWN_URL.sub("]", text)
    text = re.sub(r'<a id="[^"]+"></a>', "", text)
    return TERMS.findall(text.replace(r"\_", "_").casefold())


def build_bm25():
    strategy = SELECTED_STRATEGY
    chunks, alignment = load_chunks(strategy)
    write_json(INDEXES / "bm25.json", {
        "strategy": strategy, **alignment, "tokens": [search_terms(c["text"]) for c in chunks],
    })
    print(f"BM25: {len(chunks)} {strategy} chunks")


def load_bm25():
    """Restore BM25 from its token lists and join existing chunk metadata."""
    saved = read_json(INDEXES / "bm25.json")
    if saved["strategy"] != SELECTED_STRATEGY:
        raise ValueError("BM25 does not match the current selection; rebuild BM25")
    chunks, alignment = load_chunks(SELECTED_STRATEGY)
    if (any(saved[key] != value for key, value in alignment.items())
            or len(saved["tokens"]) != len(chunks)):
        raise ValueError("BM25 does not match the current chunks; rebuild BM25")
    return BM25Okapi(saved["tokens"]), chunks


def fulltext_search(index, query, k=TOP_K):
    terms = list(dict.fromkeys(search_terms(query)))
    if not terms:
        return []
    model, chunks = index
    # Match by term presence, including legitimate matches with a zero score.
    candidates = np.array([
        i for i, frequencies in enumerate(model.doc_freqs)
        if any(term in frequencies for term in terms)
    ], dtype=np.intp)
    if not candidates.size:
        return []
    return ranked_results(model.get_scores(terms), chunks, k, candidates)


def compare():
    questions = read_json(QUESTIONS)
    queries, _ = encode([(q["id"], q["question"]) for q in questions], "query")
    results = [{**question, "top_5": {}} for question in questions]
    for strategy in STRATEGIES:
        matrix, chunks = load_vectors(strategy)
        for query, result in zip(queries, results, strict=True):
            hits = ranked_results(matrix @ query, chunks, TOP_K)
            result["top_5"][strategy] = [
                {key: hit[key] for key in ("chunk_id", "score", "path", "start_line", "end_line", "url")}
                for hit in hits
            ]
    write_json(RESULTS, {
        "model": MODEL, "revision": REVISION, "k": TOP_K,
        "questions_sha256": sha256(QUESTIONS.read_bytes()).hexdigest(), "questions": results,
    })
    print(f"Saved top-{TOP_K} for {len(questions)} questions to {RESULTS.relative_to(DATA)}")


def check():
    vector_indexes = {strategy: load_vectors(strategy) for strategy in STRATEGIES}
    verify_lookup([chunk for _, chunks in vector_indexes.values() for chunk in chunks])
    saved = read_json(RESULTS)
    if saved["questions_sha256"] != sha256(QUESTIONS.read_bytes()).hexdigest():
        raise ValueError("Saved results do not match the probe questions")
    review = read_json(REVIEW)
    bm25 = load_bm25()
    for result in saved["questions"]:
        for strategy, index in vector_indexes.items():
            hits = vector_search(index, result["question"])
            scores = [hit["score"] for hit in hits]
            if len(hits) != TOP_K or scores != sorted(scores, reverse=True):
                raise ValueError(f"{strategy}: incorrect top-{TOP_K} order or size")
            stored = result["top_5"][strategy]
            if ([h["chunk_id"] for h in hits] != [h["chunk_id"] for h in stored]
                    or not np.allclose(scores, [h["score"] for h in stored], atol=1e-6, rtol=0)):
                raise ValueError(f"{strategy}: stored comparison differs from reloaded search")
            for hit, entry in zip(hits, stored, strict=True):
                if any(hit[key] != entry[key] for key in ("path", "start_line", "end_line", "url")):
                    raise ValueError(f"{hit['chunk_id']}: stored location differs")
            evidence = review["evidence"][result["id"]][strategy]
            if set(evidence) != {fact["id"] for fact in result["facts"]} or any(
                chunk_id not in {hit["chunk_id"] for hit in hits}
                for citations in evidence.values() for chunk_id in citations
            ):
                raise ValueError("Manual review does not match the stored top-5")

    _, chunks = bm25
    if [search_terms(c["text"]) for c in chunks] != read_json(INDEXES / "bm25.json")["tokens"]:
        raise ValueError("Saved BM25 token lists differ from chunks")
    hits = fulltext_search(bm25, "access_log_client_ip_ix")
    if not hits or not all("access_log_client_ip_ix" in search_terms(hit["text"]) for hit in hits):
        raise ValueError("BM25 failed to find a known SQL identifier")
    if [hit["score"] for hit in hits] != sorted((hit["score"] for hit in hits), reverse=True):
        raise ValueError("BM25 results are out of order")
    if fulltext_search(bm25, "  ") or fulltext_search(bm25, "zzznomatchabcdef"):
        raise ValueError("BM25 returned false matches")
    try:
        encode([("overlong probe", "word " * embedding_model().max_seq_length)], "query")
    except ValueError as error:
        if not str(error).startswith("overlong probe:"):
            raise
    else:
        raise ValueError("Input length guard accepted an oversized query")
    print("Verified both vector matrices, saved top-5, source locations, BM25 and input length guard")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build-vectors", "compare", "build-bm25", "check", "vector", "bm25"))
    parser.add_argument("query", nargs="?")
    parser.add_argument("--strategy", choices=STRATEGIES)
    args = parser.parse_args()
    actions = {"build-vectors": build_vectors, "compare": compare, "build-bm25": build_bm25, "check": check}
    if args.command in actions:
        actions[args.command]()
        return
    if args.query is None:
        parser.error("search requires a query")
    if args.command == "vector":
        strategy = args.strategy or SELECTED_STRATEGY
        hits = vector_search(load_vectors(strategy), args.query)
    else:
        hits = fulltext_search(load_bm25(), args.query)
    print(json.dumps(hits, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
