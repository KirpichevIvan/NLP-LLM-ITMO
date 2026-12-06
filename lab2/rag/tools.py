"""Read-only LangChain tools over the selected PostgreSQL documentation corpus."""

from functools import lru_cache
from pathlib import Path, PureWindowsPath
from time import perf_counter
from typing import Literal

import regex
from langchain_core.tools import ToolException, tool

from .chunks import CORPUS, ChunkLookup
from .index import SELECTED_STRATEGY, TOP_K, fulltext_search, load_bm25, load_chunks, vector_index, vector_search


GREP_MAX_MATCHES = 10
GREP_MAX_CHARS = 8_000
GREP_MAX_PATTERN = 512
GREP_TIMEOUT_SECONDS = 1.0
DIR_MAX_ENTRIES = 30
READ_MAX_LINES = 80
READ_MAX_CHARS = 12_000


@lru_cache(maxsize=1)
def _fulltext_index():
    return load_bm25()


@lru_cache(maxsize=1)
def _chunk_locations():
    chunks, _ = load_chunks(SELECTED_STRATEGY)
    return ChunkLookup(chunks), {chunk["chunk_id"]: chunk for chunk in chunks}


def _overlapping_chunks(path: str, first: int, last: int):
    lookup, by_id = _chunk_locations()
    ids = lookup.intersecting(path, first, last)
    references = [
        {key: by_id[chunk_id][key] for key in
         ("chunk_id", "document_id", "path", "start_line", "end_line", "url", "source_type")}
        for chunk_id in ids
    ]
    return {"chunk_ids": ids, "overlapping_chunks": references}


def _resolve_path(relative_path: str) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute() or PureWindowsPath(relative_path).drive or ".." in relative.parts:
        raise ToolException("Use a relative path inside the Markdown corpus, without '..'.")
    root = CORPUS.resolve()
    try:
        resolved = (root / relative).resolve()
    except (OSError, RuntimeError, ValueError):
        raise ToolException("Could not resolve the corpus path.") from None
    if not resolved.is_relative_to(root):
        raise ToolException("The path resolves outside the Markdown corpus.")
    if not resolved.exists():
        raise ToolException("The corpus path does not exist.")
    return resolved


def _relative(path: Path) -> str:
    return path.relative_to(CORPUS.resolve()).as_posix()


def _is_markdown(path: Path) -> bool:
    return path.suffix.lower() == ".md" and path.is_file()


@tool(parse_docstring=True)
def search_docs(query: str) -> list[dict]:
    """Find up to five relevant complete Markdown chunks using semantic search.

    Args:
        query: Natural-language question or search phrase.
    """
    if not query.strip():
        return []
    try:
        return vector_search(vector_index(), query, k=TOP_K)
    except ValueError as error:
        raise ToolException(str(error)) from None


@tool(parse_docstring=True)
def search_fulltext(query: str) -> list[dict]:
    """Find up to five complete Markdown chunks using BM25 for terms and SQL identifiers.

    Args:
        query: Terms or SQL identifiers to look up.
    """
    if not query.strip():
        return []
    return fulltext_search(_fulltext_index(), query, k=TOP_K)


@tool(parse_docstring=True)
def grep_corpus(
    pattern: str,
    mode: Literal["literal", "regex"] = "literal",
    directory: str = ".",
    case_sensitive: bool = True,
) -> dict:
    """Find up to ten matching Markdown lines. Chunk references describe overlap only.

    Args:
        pattern: Non-empty substring or regular expression to match within a line.
        mode: Literal substring or regular expression.
        directory: Relative corpus directory to search recursively, defaulting to the root.
        case_sensitive: Whether matching distinguishes uppercase and lowercase.
    """
    if not pattern.strip():
        raise ToolException("The grep pattern must not be empty.")
    if len(pattern) > GREP_MAX_PATTERN:
        raise ToolException(f"The grep pattern must be at most {GREP_MAX_PATTERN} characters.")
    folder = _resolve_path(directory)
    if not folder.is_dir():
        raise ToolException("The grep path must be a directory.")
    flags = 0 if case_sensitive else regex.IGNORECASE
    try:
        matcher = regex.compile(regex.escape(pattern) if mode == "literal" else pattern, flags)
    except regex.error:
        raise ToolException("Invalid regular expression.") from None

    matches = []
    remaining = GREP_MAX_CHARS
    deadline = perf_counter() + GREP_TIMEOUT_SECONDS
    seen = set()
    for entry in sorted(folder.rglob("*"), key=_relative):
        if entry.suffix.lower() != ".md":
            continue
        try:
            path = _resolve_path(_relative(entry))
        except ToolException:
            continue
        if not path.is_relative_to(folder) or not _is_markdown(path) or path in seen:
            continue
        seen.add(path)
        relative = _relative(path)
        for number, line in enumerate(path.read_bytes().decode("utf-8").splitlines(keepends=True), 1):
            timeout = deadline - perf_counter()
            if timeout <= 0:
                raise ToolException("Grep exceeded the search time limit.")
            try:
                matched = matcher.search(line.rstrip("\r\n"), timeout=timeout)
            except TimeoutError:
                raise ToolException("Grep exceeded the search time limit.") from None
            if matched is None:
                continue
            if len(matches) == GREP_MAX_MATCHES or len(line) > remaining:
                return {"matches": matches, "truncated": True}
            matches.append({
                "path": relative, "line": number, "text": line,
                **_overlapping_chunks(relative, number, number),
            })
            remaining -= len(line)
    return {"matches": matches, "truncated": False}


@tool(parse_docstring=True)
def list_dir(path: str = ".") -> dict:
    """List up to thirty corpus directories and Markdown filenames. Names are not evidence.

    Args:
        path: Relative directory inside the corpus, defaulting to the root.
    """
    folder = _resolve_path(path)
    if not folder.is_dir():
        raise ToolException("The listing path must be a directory.")
    entries = []
    for entry in sorted(folder.iterdir(), key=lambda item: item.name):
        relative = _relative(entry)
        try:
            target = _resolve_path(relative)
        except ToolException:
            continue
        if target.is_dir():
            kind = "directory"
        elif entry.suffix.lower() == ".md" and _is_markdown(target):
            kind = "file"
        else:
            continue
        if len(entries) == DIR_MAX_ENTRIES:
            return {"path": _relative(folder), "entries": entries, "truncated": True}
        entries.append({"name": entry.name, "path": relative, "type": kind})
    return {"path": _relative(folder), "entries": entries, "truncated": False}


@tool(parse_docstring=True)
def read_file(path: str, start_line: int | None = None, end_line: int | None = None) -> dict:
    """Read up to eighty whole Markdown lines. Chunk references describe overlap only.

    Args:
        path: Relative path to a Markdown file inside the corpus.
        start_line: First line to read, inclusive and one-based. Defaults to line 1.
        end_line: Last line to read, inclusive and one-based. Defaults to end of file.
    """
    file = _resolve_path(path)
    if Path(path).suffix.lower() != ".md" or not _is_markdown(file):
        raise ToolException("Only Markdown files in the corpus can be read.")
    first = start_line if start_line is not None else 1
    if first < 1 or (end_line is not None and end_line < first):
        raise ToolException("Expected 1 <= start_line <= end_line.")
    lines = file.read_bytes().decode("utf-8").splitlines(keepends=True)
    if first > len(lines):
        raise ToolException("The start line is past the end of the file.")

    requested_last = end_line if end_line is not None else len(lines)
    last = first - 1
    size = 0
    for line in lines[first - 1:min(requested_last, first + READ_MAX_LINES - 1)]:
        if size + len(line) > READ_MAX_CHARS:
            break
        size += len(line)
        last += 1
    if last < first:
        raise ToolException("The first requested line exceeds the text limit. No lines were returned.")
    relative = _relative(file)
    return {
        "path": relative, "start_line": first, "end_line": last,
        "text": "".join(lines[first - 1:last]), "truncated": last < requested_last,
        **_overlapping_chunks(relative, first, last),
    }
