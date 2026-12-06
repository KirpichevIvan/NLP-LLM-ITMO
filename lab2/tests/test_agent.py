"""Local protocol and grounding checks with a scripted search model."""

import json
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from rag import agent
from rag.grounding import context_tokenizer
from rag.index import SELECTED_STRATEGY, load_chunks


FILE = "docs/query-plans/using-explain.md"
READ_ID = "structural:postgresql-17-using-explain:94-118"


def call(name, args, index=1):
    return {"name": name, "args": args, "id": f"call-{index}", "type": "tool_call"}


def actions(*calls):
    return AIMessage(content="", tool_calls=list(calls))


def stop(*ids):
    return AIMessage(content=json.dumps({"chunk_ids": ids}))


class ScriptedModel(RunnableLambda):
    def __init__(self, replies, sources):
        self.replies = iter(replies)
        self.search_inputs = []
        self.final_inputs = []
        super().__init__(self.final_reply)
        self.sources = sources

    def bind_tools(self, tools):
        self.tools = tools
        return RunnableLambda(self.search_reply)

    def search_reply(self, messages):
        self.search_inputs.append(list(messages))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def final_reply(self, prompt):
        self.final_inputs.append(prompt.to_messages())
        return AIMessage(content=json.dumps({
            "answer": "Подтверждённый ответ.", "source_ids": self.sources, "status": "answered",
        }))


class AgentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = context_tokenizer()

    def run_scripted(self, replies, sources=(READ_ID,)):
        llm = ScriptedModel(replies, sources)
        # Observe all ToolMessages, including the ones consumed by no further call.
        messages = []
        with patch.object(agent, "ToolMessage", side_effect=lambda **kw: messages.append(kw) or ToolMessage(**kw)):
            result = agent.answer_with_agent("Как выглядит план?", llm, self.tokenizer)
        self.assertEqual(len(llm.search_inputs), result["search_llm_calls"])
        self.assertEqual(len(llm.final_inputs), result["final"]["llm_calls"])
        self.assertEqual(result["llm_calls"], result["search_llm_calls"] + result["final"]["llm_calls"])
        self.assertEqual(sum(result["tool_counts"].values()), result["tool_calls"])
        self.assertEqual({tool.name for tool in llm.tools}, set(agent.TOOLS))
        return result, llm, messages

    def test_navigation_dedup_selection_and_grounding(self):
        result, llm, messages = self.run_scripted([
            actions(call("list_dir", {"path": "docs/query-plans"})),
            actions(call("read_file", {"path": FILE, "start_line": 108, "end_line": 120}, 2),
                    call("grep_corpus", {"pattern": "EXPLAIN SELECT * FROM tenk1 WHERE unique1 = 42;"}, 3)),
            stop(READ_ID, READ_ID),
        ])
        self.assertEqual(result["stop_reason"], "model_stop")
        self.assertEqual(result["tool_calls"], 3)
        self.assertEqual(result["search_llm_calls"], 3)
        self.assertEqual(result["selection_method"], "model_priority")
        self.assertEqual(result["selection_raw_output"], stop(READ_ID, READ_ID).content)
        self.assertEqual(result["selected_ids"], [READ_ID])
        self.assertEqual(result["context_ids"], [READ_ID])
        self.assertEqual(result["final"]["validation"], "ok")
        self.assertEqual(result["final"]["sources"][0]["chunk_id"], READ_ID)
        self.assertEqual(result["steps"][0]["actions"][0]["found_ids"], [])
        self.assertEqual(result["steps"][1]["actions"][1]["rediscovered_ids"], [READ_ID])
        self.assertEqual([o["tool"] for o in result["origins"][READ_ID]], ["read_file", "grep_corpus"])
        self.assertEqual(result["origins"][READ_ID][0]["expansion"]["observed_lines"], [108, 120])
        self.assertEqual(result["origins"][READ_ID][0]["expansion"]["chunk_lines"], [94, 118])
        self.assertEqual(llm.search_inputs[1][-1].tool_call_id, "call-1")
        self.assertEqual([m["tool_call_id"] for m in messages], ["call-1", "call-2", "call-3"])
        final_messages, = llm.final_inputs
        self.assertEqual(len(final_messages), 2)
        self.assertIn("Как выглядит план?", final_messages[1].content)
        self.assertNotIn("list_dir", final_messages[1].content)

    def test_batch_counts_and_skipped_calls(self):
        result, _, messages = self.run_scripted([
            actions(call("read_file", {"path": FILE, "start_line": 108, "end_line": 108}),
                    *(call("list_dir", {}, i) for i in range(2, 11))),
        ])
        self.assertEqual(result["stop_reason"], "tool_limit")
        self.assertIsNone(result["selection_raw_output"])
        self.assertEqual(result["selection_method"], "discovery_order")
        self.assertEqual(result["selected_ids"], [READ_ID])
        self.assertEqual(result["tool_calls"], 8)
        self.assertEqual(result["search_llm_calls"], 1)
        self.assertEqual(result["final"]["llm_calls"], 1)
        self.assertEqual(len(messages), 10)
        self.assertTrue(all(m["status"] == "error" for m in messages[8:]))
        self.assertTrue(all(not a["executed"] for a in result["steps"][0]["actions"][8:]))

    def test_validation_unknown_tool_and_recovery(self):
        invalid = AIMessage(content="", invalid_tool_calls=[{
            "name": "read_file", "args": "{", "id": "bad-json", "error": "parse error",
        }])
        result, llm, messages = self.run_scripted([
            actions(call("unknown", {}), call("read_file", {}, 2),
                    call("read_file", {"path": "/tmp/outside.md"}, 3)),
            invalid,
            actions(call("read_file", {"path": FILE, "start_line": 108, "end_line": 108}, 4)),
            stop("fake-id"),
        ])
        self.assertEqual([m["status"] for m in messages], ["error"] * 4 + ["success"])
        self.assertEqual(messages[3]["tool_call_id"], "bad-json")
        self.assertNotIn("/tmp/outside.md", json.dumps(result))
        self.assertEqual(llm.search_inputs[1][-1].status, "error")
        self.assertEqual(result["tool_counts"]["unknown"], 1)
        self.assertEqual(result["tool_calls"], 5)
        self.assertEqual(result["selection_method"], "discovery_order")
        self.assertEqual(result["requested_ids"], ["fake-id"])
        self.assertEqual(result["selection_raw_output"], stop("fake-id").content)
        self.assertEqual(result["context_ids"], [READ_ID])
        self.assertEqual(result["final"]["validation"], "ok")

    def test_no_matches_and_no_evidence(self):
        result, llm, messages = self.run_scripted([
            actions(call("search_fulltext", {"query": "nosuchtermzzzz"})),
            stop(),
        ])
        self.assertEqual(messages[0]["status"], "success")
        self.assertEqual(result["steps"][0]["actions"][0]["result"], [])
        self.assertEqual(result["accumulated_ids"], [])
        self.assertEqual(result["final"]["answer"]["status"], "insufficient_context")
        self.assertEqual(llm.final_inputs, [])

    def test_explicit_empty_selection_discards_accumulated_chunks(self):
        raw = '  {"chunk_ids":[]}\n'
        reply = AIMessage(content=[
            {"type": "reasoning", "reasoning": "hidden reasoning"},
            {"type": "text", "text": raw},
        ])
        result, llm, _ = self.run_scripted([
            actions(call("read_file", {"path": FILE, "start_line": 108, "end_line": 108})),
            reply,
        ])
        self.assertEqual(result["accumulated_ids"], [READ_ID])
        self.assertEqual(result["requested_ids"], [])
        self.assertEqual(result["selected_ids"], [])
        self.assertEqual(result["selection_method"], "model_priority")
        self.assertEqual(result["selection_raw_output"], raw)
        self.assertEqual(result["final"]["answer"]["status"], "insufficient_context")
        self.assertEqual(llm.final_inputs, [])
        self.assertNotIn("hidden reasoning", json.dumps(result))

    def test_invalid_json_falls_back_to_discovery_order(self):
        raw = '{"chunk_ids":'
        result, _, _ = self.run_scripted([
            actions(call("read_file", {"path": FILE, "start_line": 108, "end_line": 108})),
            AIMessage(content=raw),
        ])
        self.assertIsNone(result["requested_ids"])
        self.assertEqual(result["selection_raw_output"], raw)
        self.assertEqual(result["selection_method"], "discovery_order")
        self.assertEqual(result["selected_ids"], [READ_ID])

    def test_iteration_limit_and_search_failure(self):
        with patch.object(agent, "MAX_SEARCH_ITERATIONS", 2):
            result, _, _ = self.run_scripted([
                actions(call("list_dir", {})), actions(call("list_dir", {"path": "docs"}, 2)),
            ])
        self.assertEqual(result["stop_reason"], "iteration_limit")
        self.assertEqual(result["search_llm_calls"], 2)
        technical, _, _ = self.run_scripted([RuntimeError("secret details")])
        self.assertEqual(technical["stop_reason"], "search_api_error")
        self.assertEqual(technical["final"]["validation"], "search_api_error")
        self.assertIsNone(technical["final"]["answer"])
        self.assertIsNone(technical["selection_raw_output"])
        self.assertNotIn("secret details", json.dumps(technical))
        bad_tool, _, _ = self.run_scripted([actions(call("read_file", {})), stop()])
        self.assertEqual(bad_tool["selection_method"], "model_priority")
        self.assertEqual(bad_tool["final"]["validation"], "tool_errors")
        self.assertIsNone(bad_tool["final"]["answer"])

    def test_budget_and_final_source_validation(self):
        records, _ = load_chunks(SELECTED_STRATEGY)
        large_hits = sorted(records, key=lambda c: -c["token_count"])[:5]
        search = Mock()
        search.name = "search_docs"
        search.invoke.return_value = large_hits
        with patch.dict(agent.TOOLS, {"search_docs": search}):
            result, llm, _ = self.run_scripted([
                actions(call("search_docs", {"query": "SQL"})),
                stop(*(hit["chunk_id"] for hit in large_hits)),
            ], sources=("invented",))
        self.assertLess(len(result["context_ids"]), len(large_hits))
        self.assertLessEqual(result["context_tokens_e5"], 2048)
        self.assertEqual(result["final"]["validation"], "source_validation_error")
        content = llm.final_inputs[0][1].content
        for hit in large_hits:
            self.assertEqual(f"[ID: {hit['chunk_id']}]" in content, hit["chunk_id"] in result["context_ids"])


if __name__ == "__main__":
    unittest.main()
