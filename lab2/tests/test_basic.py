"""Local checks for the baseline RAG, without calling the university API."""

import json
import unittest
from unittest.mock import Mock

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag.basic import answer_question
from rag.grounding import Answer, build_context, context_tokenizer, validate_sources
from rag.chunks import ChunkLookup, CORPUS
from rag.index import load_vectors, SELECTED_STRATEGY


class BasicRagTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.chunks = load_vectors(SELECTED_STRATEGY)
        cls.tokenizer = context_tokenizer()
        cls.hit = cls.chunks[0]
        cls.chunk_id = cls.hit["chunk_id"]

    def invoke(self, content, hits=None, finish_reason="stop"):
        search = Mock(return_value=[self.hit] if hits is None else hits)
        response = Mock(return_value=AIMessage(content=content, response_metadata={"finish_reason": finish_reason}, usage_metadata={
            "input_tokens": 10, "output_tokens": 7, "total_tokens": 17,
        }))
        result = answer_question("Что говорится в документе?", search, RunnableLambda(response), self.tokenizer)
        search.assert_called_once_with("Что говорится в документе?")
        self.assertEqual(response.call_count, result["llm_calls"])
        return result

    def test_one_call_and_source_location(self):
        result = self.invoke(json.dumps({"answer": "Пример.", "source_ids": [self.chunk_id], "status": "answered"}))
        self.assertEqual(result["llm_calls"], 1)
        self.assertEqual(result["validation"], "ok")
        self.assertEqual(result["usage"]["input_tokens"], 10)
        source, = result["sources"]
        lookup = ChunkLookup(self.chunks)
        path, first, last = lookup.location(source["chunk_id"])
        self.assertEqual((path, first, last), (source["path"], source["start_line"], source["end_line"]))
        lines = (CORPUS / path).read_bytes().decode().splitlines(keepends=True)
        self.assertEqual("".join(lines[first - 1:last]), self.hit["text"])
        self.assertEqual(source["url"], self.hit["url"])

    def test_budget_counts_formatting_and_skips_whole_chunk(self):
        first, later = self.chunks[:2]
        context, size, included = build_context([first], self.tokenizer)
        self.assertIn(first["text"], context)
        self.assertEqual(size, len(self.tokenizer.encode(context, add_special_tokens=False).ids))
        self.assertGreater(size, first["token_count"])
        large = {**first, "text": "SQL " * 3000}
        context, count, included = build_context([large, later], self.tokenizer)
        self.assertLessEqual(count, 2048)
        self.assertEqual(included, [later])
        self.assertIn(later["text"], context)
        self.assertEqual(self.invoke("unused", [large])["validation"], "context_error")

    def test_empty_retrieval(self):
        result = self.invoke("unused", [])
        self.assertEqual((result["validation"], result["llm_calls"]), ("empty_retrieval", 0))
        self.assertIsNone(result["answer"])

    def test_invalid_json_and_schema(self):
        for content, expected in (
            ('{"answer":"partial JSON","source_ids":[],"status":"insufficient_context"', "invalid_json"),
            ('{"answer":" ","source_ids":[],"status":"insufficient_context"}', "schema_error"),
            ('{"answer":"Текст","source_ids":"id","status":"answered"}', "schema_error"),
        ):
            with self.subTest(content=content):
                self.assertEqual(self.invoke(content)["validation"], expected)

    def test_empty_output_and_generation_limit(self):
        empty = self.invoke(" ")
        self.assertEqual(empty["validation"], "empty_output")
        limited = self.invoke("", finish_reason="length")
        self.assertEqual(limited["validation"], "generation_limit")
        self.assertEqual(limited["finish_reason"], "length")
        self.assertEqual(limited["usage"]["output_tokens"], 7)
        self.assertEqual(self.invoke("{", finish_reason="length")["validation"], "generation_limit")

    def test_invalid_source_ids(self):
        for ids in (["invented"], [self.chunks[1]["chunk_id"]], []):
            with self.subTest(ids=ids):
                content = json.dumps({"answer": "Пример.", "source_ids": ids, "status": "answered"})
                self.assertEqual(self.invoke(content)["validation"], "source_validation_error")
        answer = Answer(answer="Сведений нет.", source_ids=[], status="insufficient_context")
        self.assertEqual(validate_sources(answer, []), [])

    def test_api_error_is_recorded_without_exception_details(self):
        response = Mock(side_effect=RuntimeError("internal detail"))
        result = answer_question("Вопрос", lambda _: [self.hit], RunnableLambda(response), self.tokenizer)
        response.assert_called_once()
        self.assertEqual(result["error"], {"kind": "api_error", "message": "RuntimeError"})
        self.assertIsNone(result["answer"])


if __name__ == "__main__":
    unittest.main()
