"""Corpus tool tests using the saved indexes and temporary filesystem fixtures."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from langchain_core.tools import ToolException
from pydantic import ValidationError

from rag import tools
from rag.basic import search, vector_index
from rag.chunks import CORPUS, ChunkLookup


EXPLAIN = "docs/query-plans/using-explain.md"


class CorpusToolsTest(unittest.TestCase):
    def test_semantic_search_matches_baseline(self):
        query = "Почему PostgreSQL хранит в индексе результат вычисляемого выражения?"
        hits = tools.search_docs.invoke({"query": query})
        self.assertEqual(hits, search(query))
        self.assertEqual(len(hits), 5)
        self.assertIs(tools.vector_index(), vector_index())
        self.assertEqual([hit["score"] for hit in hits], sorted((h["score"] for h in hits), reverse=True))

    def test_bm25_identifier_and_limit(self):
        hits = tools.search_fulltext.invoke({"query": "access_log_client_ip_ix"})
        self.assertEqual(hits[0]["chunk_id"], "structural:postgresql-17-indexes-partial:11-50")
        self.assertIn("access_log_client_ip_ix", hits[0]["text"])
        common = tools.search_fulltext.invoke({"query": "index"})
        self.assertEqual(len(common), 5)
        self.assertEqual([hit["score"] for hit in common], sorted((h["score"] for h in common), reverse=True))
        self.assertEqual(tools.search_fulltext.invoke({"query": "zznoexactmatchzz"}), [])

    def test_grep_literal_regex_and_scope(self):
        found = tools.grep_corpus.invoke({"pattern": "EXPLAIN ANALYZE", "directory": "docs/query-plans"})
        self.assertEqual(len(found["matches"]), 10)
        self.assertTrue(found["truncated"])
        for hit in found["matches"]:
            self.assertEqual(hit["path"], EXPLAIN)
            self.assertIn("EXPLAIN ANALYZE", hit["text"])
            self.assert_overlap(hit, hit["line"], hit["line"])
        regex = tools.grep_corpus.invoke({
            "pattern": r"^explain\s+analyze select \*", "mode": "regex", "case_sensitive": False,
        })
        self.assertTrue(regex["matches"])
        self.assertTrue(all(hit["text"].startswith("EXPLAIN ANALYZE SELECT *") for hit in regex["matches"]))
        self.assertEqual(tools.grep_corpus.invoke({"pattern": r"^explain\s+"})["matches"], [])
        index_mentions = tools.grep_corpus.invoke({
            "pattern": "EXPLAIN ANALYZE", "directory": "docs/indexes",
        })["matches"]
        self.assertEqual(
            [hit["path"] for hit in index_mentions], ["docs/indexes/examining-index-usage.md"],
        )
        with self.assertRaisesRegex(ToolException, "Invalid regular expression"):
            tools.grep_corpus.invoke({"pattern": "[", "mode": "regex"})

    def test_list_and_read(self):
        root = tools.list_dir.invoke({})
        self.assertEqual(root["entries"], [{"name": "docs", "path": "docs", "type": "directory"}])
        folder = tools.list_dir.invoke({"path": "docs/query-plans"})
        self.assertEqual(folder["entries"], [{"name": "using-explain.md", "path": EXPLAIN, "type": "file"}])
        self.assertNotIn("chunk_ids", folder)
        lines = (CORPUS / EXPLAIN).read_bytes().decode("utf-8").splitlines(keepends=True)
        for args in ({}, {"start_line": 108, "end_line": 120}):
            read = tools.read_file.invoke({"path": EXPLAIN, **args})
            first, last = read["start_line"], read["end_line"]
            self.assertEqual(read["text"], "".join(lines[first - 1:last]))
            self.assert_overlap(read, first, last)
            if args:
                self.assertEqual((first, last, read["truncated"]), (108, 120, False))
            else:
                self.assertTrue(read["truncated"])
                self.assertLessEqual(last - first + 1, tools.READ_MAX_LINES)
                self.assertLessEqual(len(read["text"]), tools.READ_MAX_CHARS)
        shorter = "docs/indexes/indexes-and-collations.md"
        full = tools.read_file.invoke({"path": shorter})
        self.assertEqual(full["text"], (CORPUS / shorter).read_text(encoding="utf-8"))
        self.assertFalse(full["truncated"])

    def assert_overlap(self, result, first, last):
        _, records = vector_index()
        lookup = ChunkLookup(records)
        ids = lookup.intersecting(result["path"], first, last)
        self.assertTrue(ids)
        self.assertEqual(result["chunk_ids"], ids)
        self.assertEqual([chunk["chunk_id"] for chunk in result["overlapping_chunks"]], ids)
        for reference in result["overlapping_chunks"]:
            self.assertNotIn("text", reference)
            path, start, end = lookup.location(reference["chunk_id"])
            self.assertEqual((path, start, end), (
                reference["path"], reference["start_line"], reference["end_line"],
            ))
            record = next(c for c in records if c["chunk_id"] == reference["chunk_id"])
            self.assertEqual(reference["url"], record["url"])

    def test_empty_and_invalid_inputs(self):
        self.assertEqual(tools.search_docs.invoke({"query": " "}), [])
        self.assertEqual(tools.search_fulltext.invoke({"query": ""}), [])
        with self.assertRaisesRegex(ToolException, "empty"):
            tools.grep_corpus.invoke({"pattern": " "})
        with self.assertRaises(ValidationError):
            tools.grep_corpus.invoke({"pattern": "a", "mode": "other"})
        with self.assertRaisesRegex(ToolException, "at most"):
            tools.grep_corpus.invoke({"pattern": "a" * 513})
        for tool, args in (
            (tools.read_file, {"path": "absent.md"}),
            (tools.list_dir, {"path": "absent"}),
            (tools.grep_corpus, {"pattern": "x", "directory": "absent"}),
        ):
            with self.subTest(tool=tool.name), self.assertRaisesRegex(ToolException, "does not exist"):
                tool.invoke(args)
        with self.assertRaisesRegex(ToolException, "Expected 1"):
            tools.read_file.invoke({"path": EXPLAIN, "start_line": 2, "end_line": 1})
        with self.assertRaisesRegex(ToolException, "past the end"):
            tools.read_file.invoke({"path": EXPLAIN, "start_line": 10000})

    def test_text_limits_and_stable_listing(self):
        with TemporaryDirectory() as work, patch.object(tools, "CORPUS", Path(work)):
            root = Path(work)
            line = "x" * 3000 + "\n"
            for i in reversed(range(35)):
                (root / f"{i:02}.md").write_text(line * 12)
            listing = tools.list_dir.invoke({})
            self.assertEqual([entry["name"] for entry in listing["entries"]], [f"{i:02}.md" for i in range(30)])
            self.assertTrue(listing["truncated"])
            grep = tools.grep_corpus.invoke({"pattern": "x"})
            self.assertEqual(len(grep["matches"]), 2)
            self.assertTrue(grep["truncated"])
            self.assertLessEqual(sum(len(hit["text"]) for hit in grep["matches"]), tools.GREP_MAX_CHARS)
            read = tools.read_file.invoke({"path": "00.md", "start_line": 2, "end_line": 10})
            self.assertEqual((read["start_line"], read["end_line"], read["text"]), (2, 4, line * 3))
            self.assertTrue(read["truncated"])
            (root / "long.md").write_text("x" * (tools.READ_MAX_CHARS + 1))
            with self.assertRaisesRegex(ToolException, "No lines were returned"):
                tools.read_file.invoke({"path": "long.md"})

    def test_unsafe_paths_and_non_markdown(self):
        with TemporaryDirectory() as work:
            outside = Path(work)
            corpus = outside / "corpus"
            corpus.mkdir()
            (outside / "example.md").write_text("temporary marker")
            (corpus / "escape.md").symlink_to(outside / "example.md")
            (corpus / "escape_dir").symlink_to(outside, target_is_directory=True)
            (corpus / "not_markdown.txt").write_text("temporary marker")
            (corpus / "inside").mkdir()
            (corpus / "neighbor.md").write_text("temporary marker")
            (corpus / "inside" / "neighbor.md").symlink_to(corpus / "neighbor.md")
            with patch.object(tools, "CORPUS", corpus):
                for path in (str(outside / "example.md"), "../example.md", "escape.md", "escape_dir/example.md"):
                    with self.subTest(path=path), self.assertRaises(ToolException):
                        tools.read_file.invoke({"path": path})
                for path in (str(outside), "..", "escape_dir"):
                    with self.subTest(path=path), self.assertRaises(ToolException):
                        tools.grep_corpus.invoke({"pattern": "temporary", "directory": path})
                    with self.assertRaises(ToolException):
                        tools.list_dir.invoke({"path": path})
                listing = tools.list_dir.invoke({})
                self.assertEqual([entry["name"] for entry in listing["entries"]], ["inside", "neighbor.md"])
                self.assertEqual(tools.grep_corpus.invoke({
                    "pattern": "temporary", "directory": "inside",
                })["matches"], [])
                with self.assertRaisesRegex(ToolException, "Only Markdown"):
                    tools.read_file.invoke({"path": "not_markdown.txt"})


if __name__ == "__main__":
    unittest.main()
