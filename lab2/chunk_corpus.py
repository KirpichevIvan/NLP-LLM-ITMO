"""Split the PostgreSQL 17 corpus into line-addressable chunks."""

import argparse
from collections import defaultdict
import json
from os.path import commonprefix
import re
from statistics import mean, median
from urllib.parse import urlparse

from tokenizers import Tokenizer

from prepare_corpus import DATA, FENCED_BLOCK


CORPUS = DATA / "corpus"
OUTPUT = DATA / "chunks"
MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
LIMIT = 400
OVERLAP = 50
STRATEGIES = ("fixed-size", "structural")
HEADING = re.compile(r"^(#{1,6}) +(.+)")
ANCHOR = re.compile(r'<a id="([^"]+)"></a>')


class ChunkLookup:
    """Resolve saved chunks in either direction using inclusive line ranges."""

    def __init__(self, chunks):
        self.by_id = {}
        self.by_path = defaultdict(list)
        for chunk in chunks:
            chunk_id = chunk["chunk_id"]
            if chunk_id in self.by_id:
                raise ValueError(f"Duplicate chunk ID: {chunk_id}")
            location = (chunk["path"], chunk["start_line"], chunk["end_line"])
            self.by_id[chunk_id] = location
            self.by_path[chunk["path"]].append((chunk_id, *location[1:]))

    def location(self, chunk_id):
        return self.by_id[chunk_id]

    def intersecting(self, path, start_line, end_line):
        if not 1 <= start_line <= end_line:
            raise ValueError("Expected 1 <= start_line <= end_line")
        return [
            chunk_id
            for chunk_id, first, last in self.by_path.get(path, ())
            if first <= end_line and start_line <= last
        ]


def document_structure(text, lines, source):
    """Return section boundaries, per-line ancestor anchors and fenced ranges."""
    fences = {
        text.count("\n", 0, match.start()): text.count("\n", 0, match.end()) + 1
        for match in FENCED_BLOCK.finditer(text)
    }
    code_lines = {i for start, stop in fences.items() for i in range(start, stop)}
    stack = []
    sections = {0, len(lines)}
    ancestors = [()] * len(lines)
    seen_anchors = []
    headings = iter(source["headings"])
    pending = None
    for i, line in enumerate(lines):
        if i not in code_lines:
            marker = ANCHOR.fullmatch(line.rstrip("\r\n"))
            if marker:
                pending = (i, marker[1])
            heading = HEADING.match(line)
            if heading:
                level = len(heading[1])
                metadata = next(headings, None)
                if metadata is None:
                    raise ValueError(f"{source['markdown_path']}:{i + 1}: unexpected heading")
                anchor = metadata["anchor"]
                start = i
                if anchor:
                    if not pending or pending[1] != anchor:
                        raise ValueError(f"{source['markdown_path']}:{i + 1}: missing anchor {anchor}")
                    start = pending[0]
                    seen_anchors.append(anchor)
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, anchor, metadata["title"].startswith("Example ")))
                sections.add(start)
                ancestors[start:i] = [tuple(item[1] for item in stack if item[1])] * (i - start)

            # The corpus converter renders DocBook's example-break as two spaces.
            if line == "  \n" and stack and stack[-1][2]:
                stack.pop()
                sections.add(i)
            if line.strip() and not marker:
                pending = None
        ancestors[i] = tuple(item[1] for item in stack if item[1])

    if next(headings, None) is not None or len(seen_anchors) != len(set(seen_anchors)):
        raise ValueError(f"{source['markdown_path']}: inconsistent heading metadata")
    return sorted(sections), ancestors, fences


def fixed_ranges(line_count, size):
    start = 0
    while start < line_count:
        stop = start + 1
        if size(start, stop) > LIMIT:
            yield start, stop
            start = stop
            continue
        while stop < line_count and size(start, stop + 1) <= LIMIT:
            stop += 1
        yield start, stop
        if stop == line_count:
            return

        next_start = stop
        # Keep the longest whole-line suffix that leaves room for new content.
        while next_start > start + 1:
            candidate = next_start - 1
            if size(candidate, stop) > OVERLAP or size(candidate, stop + 1) > LIMIT:
                break
            next_start = candidate
        start = next_start


def structural_ranges(lines, sections, fences, size):
    for first, last in zip(sections, sections[1:]):
        units = []
        cursor = first
        while cursor < last:
            stop = fences.get(cursor, cursor + 1)
            if cursor not in fences:
                while stop < last and stop not in fences and lines[stop - 1].strip():
                    stop += 1
            if size(cursor, stop) > LIMIT:
                # Prefer breaks inside oversized blocks, such as between SQL
                # and the associated plan. Fall back to whole lines if needed.
                breaks = [cursor, *(i for i in range(cursor + 1, stop) if not lines[i - 1].strip()), stop]
                for a, b in zip(breaks, breaks[1:]):
                    if size(a, b) <= LIMIT:
                        units.append((a, b))
                    else:
                        units.extend((i, i + 1) for i in range(a, b))
            else:
                units.append((cursor, stop))
            cursor = stop

        start = stop = first
        for unit_start, unit_stop in units:
            if size(unit_start, unit_stop) > LIMIT:
                if start < stop:
                    yield start, stop
                yield unit_start, unit_stop
                start = stop = unit_stop
                continue
            if start < stop and size(start, unit_stop) > LIMIT:
                yield start, stop
                start = unit_start
            stop = unit_stop
        if start < stop:
            yield start, stop


def build_chunks(sources, tokenizer):
    chunks = {strategy: [] for strategy in STRATEGIES}
    seen_paths = set()
    for source in sources:
        relpath = source["markdown_path"].removeprefix("corpus/")
        markdown_path = CORPUS / relpath
        if not markdown_path.resolve().is_relative_to(CORPUS) or relpath in seen_paths:
            raise ValueError(f"Invalid or duplicate corpus path: {relpath}")
        seen_paths.add(relpath)
        url = urlparse(source["url"])
        if (url.scheme, url.netloc) != ("https", "www.postgresql.org") or not url.path.startswith("/docs/17/"):
            raise ValueError(f"Invalid source URL: {source['url']}")

        text = markdown_path.read_bytes().decode("utf-8")
        lines = text.splitlines(keepends=True)
        sections, ancestors, fences = document_structure(text, lines, source)
        sizes = {}

        def size(start, stop):
            interval = (start, stop)
            if interval not in sizes:
                sizes[interval] = len(tokenizer.encode("".join(lines[start:stop]), add_special_tokens=False).ids)
            return sizes[interval]

        oversized = {i for i in range(len(lines)) if size(i, i + 1) > LIMIT}
        for i in sorted(oversized):
            print(f"Строка длиннее лимита: {relpath}:{i + 1} ({size(i, i + 1)} токенов)")

        ranges = {
            "fixed-size": fixed_ranges(len(lines), size),
            "structural": structural_ranges(lines, sections, fences, size),
        }
        for strategy, spans in ranges.items():
            covered = [0] * len(lines)
            complete_fences = set()
            previous = (0, 0)
            for start, stop in spans:
                count = size(start, stop)
                if count > LIMIT and (stop != start + 1 or start not in oversized):
                    raise ValueError(f"{relpath}:{start + 1}: unexpected size {count}")
                chunk_text = "".join(lines[start:stop])
                if not chunk_text.strip() or start > previous[1] or stop <= previous[1]:
                    raise ValueError(f"{relpath}:{start + 1}: empty chunk, gap or invalid order")
                if strategy == "structural":
                    if start != previous[1] or any(start < boundary < stop for boundary in sections):
                        raise ValueError(f"{relpath}:{start + 1}: invalid structural boundary")
                    complete_fences.update(
                        a for a, b in fences.items() if start <= a and b <= stop
                    )
                elif start < previous[1] and size(start, previous[1]) > OVERLAP:
                    raise ValueError(f"{relpath}:{start + 1}: overlap exceeds {OVERLAP}")

                shared = commonprefix(ancestors[start:stop])
                chunks[strategy].append({
                    "chunk_id": f"{strategy}:{source['document_id']}:{start + 1}-{stop}",
                    "text": chunk_text,
                    "document_id": source["document_id"],
                    "source_type": source["source_type"],
                    "path": relpath,
                    "start_line": start + 1,
                    "end_line": stop,
                    "url": source["url"] + (f"#{shared[-1]}" if shared else ""),
                    "strategy": strategy,
                    "token_count": count,
                    "oversized_line": count > LIMIT,
                })
                for i in range(start, stop):
                    covered[i] += 1
                previous = (start, stop)

            if not all(covered):
                raise ValueError(f"{relpath}: uncovered lines in {strategy}")
            if strategy == "structural" and any(
                start not in complete_fences and size(start, stop) <= LIMIT
                for start, stop in fences.items()
            ):
                raise ValueError(f"{relpath}: a fenced block was split unnecessarily")

    expected = {path.relative_to(CORPUS).as_posix() for path in CORPUS.rglob("*.md")}
    if seen_paths != expected:
        raise ValueError("Markdown paths in sources.json do not match the corpus")
    return chunks


def verify_lookup(chunks):
    lookup = ChunkLookup(chunks)
    documents = {
        path: (CORPUS / path).read_bytes().decode("utf-8").splitlines(keepends=True)
        for path in lookup.by_path
    }
    for chunk in chunks:
        path, first, last = lookup.location(chunk["chunk_id"])
        if chunk["text"] != "".join(documents[path][first - 1:last]):
            raise ValueError(f"{chunk['chunk_id']}: text differs from the original lines")
        for start, end in ((first, first), (last, last), (first, last)):
            expected = [
                record["chunk_id"] for record in chunks
                if record["path"] == path and record["start_line"] <= end and record["end_line"] >= start
            ]
            if lookup.intersecting(path, start, end) != expected:
                raise ValueError(f"{path}:{start}-{end}: incorrect reverse lookup")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify saved JSONL without writing")
    parser.add_argument("--examples", action="store_true", help="show three excerpts per strategy")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    sources = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
    results = build_chunks(sources, tokenizer)
    verify_lookup([chunk for chunks in results.values() for chunk in chunks])

    for strategy, chunks in results.items():
        path = OUTPUT / f"{strategy}.jsonl"
        payload = "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks).encode("utf-8")
        if args.check:
            if path.read_bytes() != payload:
                parser.exit(1, f"{path}: saved chunks differ from regenerated chunks\n")
        else:
            OUTPUT.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)

        sizes = [chunk["token_count"] for chunk in chunks]
        print(
            f"{strategy}: {len(chunks)} чанков, min={min(sizes)}, max={max(sizes)}, "
            f"mean={mean(sizes):.2f}, median={median(sizes):g}, >{LIMIT}={sum(n > LIMIT for n in sizes)}"
        )
        if args.examples:
            for document, needle in (
                ("indexes-types", "### 11.2.1."),
                ("using-explain", "EXPLAIN SELECT * FROM tenk1;"),
                ("indexes-partial", "CREATE INDEX access_log_client_ip_ix"),
            ):
                sample = next(
                    chunk for chunk in chunks
                    if chunk["document_id"] == f"postgresql-17-{document}" and needle in chunk["text"]
                )
                print(f"  {sample['chunk_id']} ({sample['token_count']} токенов) {sample['url']}")
                snippet = sample["text"].split(needle, 1)[1]
                print(f"  {needle}{snippet[:160].rstrip()}…")


if __name__ == "__main__":
    main()
