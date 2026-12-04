"""Offline contracts for the optional remote LLM path of the verification agent. No network is used."""
from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import patch

import httpx

from app.services import verification_agent as agent


def history():
    return [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "claim"},
        {"role": "user", "content": "auto search results"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "search_web", "arguments": {"query": "a"}}},
            {"function": {"name": "search_news", "arguments": json.dumps({"query": "b"})}}]},
        {"role": "tool", "content": "[1]"},
        {"role": "tool", "content": "[2]"},
        {"role": "user", "content": "stop searching"},
    ]


class ConversionTest(unittest.TestCase):
    def test_system_is_separated_and_user_turns_are_merged(self):
        system, messages = agent._to_anthropic_messages(history())
        self.assertEqual(system, "SYS")
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user"])
        self.assertEqual([b["text"] for b in messages[0]["content"]], ["claim", "auto search results"])

    def test_tool_results_pair_with_tool_calls_by_order(self):
        _system, messages = agent._to_anthropic_messages(history())
        uses = [b for b in messages[1]["content"] if b["type"] == "tool_use"]
        results = messages[2]["content"][:2]
        self.assertEqual([u["name"] for u in uses], ["search_web", "search_news"])
        self.assertEqual(uses[1]["input"], {"query": "b"})
        self.assertEqual([r["tool_use_id"] for r in results], [u["id"] for u in uses])
        self.assertEqual(results[0]["content"], "[1]")
        self.assertEqual(messages[2]["content"][2], {"type": "text", "text": "stop searching"})

    def test_response_is_converted_to_ollama_shape(self):
        out = agent._from_anthropic_response({"content": [
            {"type": "text", "text": "hi"}, {"type": "tool_use", "id": "x", "name": "search_web", "input": {"query": "q"}}]})
        self.assertEqual(out["message"]["content"], "hi")
        self.assertEqual(out["message"]["tool_calls"], [{"function": {"name": "search_web", "arguments": {"query": "q"}}}])
        self.assertNotIn("tool_calls", agent._from_anthropic_response({"content": [{"type": "text", "text": "{}"}]})["message"])


class RequestTest(unittest.TestCase):
    def run_call(self, env, use_tools=True):
        seen = {}

        def handler(request: httpx.Request):
            seen["url"], seen["headers"], seen["body"] = str(request.url), request.headers, json.loads(request.content)
            return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}]})

        async def go():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                return await agent._call_anthropic(client, history()[:2], use_tools)

        with patch.dict("os.environ", env, clear=False), patch.object(agent, "LLM_PROVIDER", "anthropic"):
            return asyncio.run(go()), seen

    def test_blocked_without_explicit_flag(self):
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "k", "ALLOW_REMOTE_LLM": "0"}, clear=False), \
                patch.object(agent, "LLM_PROVIDER", "anthropic"):
            async def go():
                async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
                    await agent._call_anthropic(client, history()[:2], True)
            with self.assertRaises(RuntimeError):
                asyncio.run(go())

    def test_request_shape_and_key_header(self):
        out, seen = self.run_call({"ANTHROPIC_API_KEY": "test-key", "ALLOW_REMOTE_LLM": "1"})
        self.assertEqual(out["message"]["content"], "ok")
        self.assertTrue(seen["url"].endswith("/v1/messages"))
        self.assertEqual(seen["headers"]["x-api-key"], "test-key")
        self.assertEqual(seen["body"]["system"], "SYS")
        self.assertEqual({t["name"] for t in seen["body"]["tools"]}, {t["function"]["name"] for t in agent.TOOLS})
        self.assertIn("input_schema", seen["body"]["tools"][0])
        self.assertLessEqual(seen["body"]["max_tokens"], 4096)

    def test_no_tools_in_final_round(self):
        _out, seen = self.run_call({"ANTHROPIC_API_KEY": "test-key", "ALLOW_REMOTE_LLM": "1"}, use_tools=False)
        self.assertNotIn("tools", seen["body"])

    def test_local_provider_never_touches_remote(self):
        from unittest.mock import AsyncMock
        with patch.object(agent, "LLM_PROVIDER", "ollama"),                 patch.object(agent, "_call_ollama", new=AsyncMock(return_value={"message": {"content": "local"}})) as local,                 patch.object(agent, "_call_anthropic", new=AsyncMock()) as remote_a,                 patch.object(agent, "_call_gemini", new=AsyncMock()) as remote_g:
            out = asyncio.run(agent._call_llm(None, history()[:2], True))
        self.assertEqual(out["message"]["content"], "local")
        local.assert_awaited_once()
        remote_a.assert_not_awaited()
        remote_g.assert_not_awaited()


class GeminiTest(unittest.TestCase):
    def test_openai_style_conversion_pairs_tool_ids(self):
        out = agent._to_openai_messages(history())
        assistant = next(m for m in out if m["role"] == "assistant")
        tools = [m for m in out if m["role"] == "tool"]
        self.assertEqual([c["function"]["name"] for c in assistant["tool_calls"]], ["search_web", "search_news"])
        self.assertIsInstance(assistant["tool_calls"][0]["function"]["arguments"], str)
        self.assertEqual([t["tool_call_id"] for t in tools], [c["id"] for c in assistant["tool_calls"]])

    def test_response_arguments_are_parsed(self):
        out = agent._from_openai_response({"choices": [{"message": {"content": None, "tool_calls": [
            {"id": "a", "function": {"name": "search_web", "arguments": "{\"query\": \"q\"}"}}]}}]})
        self.assertEqual(out["message"]["tool_calls"][0]["function"]["arguments"], {"query": "q"})
        self.assertEqual(out["message"]["content"], "")

    def test_thought_signature_is_echoed_back(self):
        reply = agent._from_openai_response({"choices": [{"message": {"tool_calls": [
            {"id": "c1", "extra_content": {"google": {"thought_signature": "SIG"}},
             "function": {"name": "search_web", "arguments": "{}"}}]}}]})
        call = reply["message"]["tool_calls"][0]
        history_with_call = [{"role": "user", "content": "x"},
                             {"role": "assistant", "content": "", "tool_calls": [call]},
                             {"role": "tool", "content": "[]"}]
        out = agent._to_openai_messages(history_with_call)
        sent = out[1]["tool_calls"][0]
        self.assertEqual(sent["extra_content"]["google"]["thought_signature"], "SIG")
        self.assertEqual(sent["id"], "c1")
        self.assertEqual(out[2]["tool_call_id"], "c1")

    def test_request_goes_to_gemini_with_bearer_key(self):
        seen = {}

        def handler(request: httpx.Request):
            seen["url"], seen["auth"], seen["body"] = str(request.url), request.headers["authorization"], json.loads(request.content)
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        async def go():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                return await agent._call_gemini(client, history()[:2], True)

        env = {"GEMINI_API_KEY": "test-key", "ALLOW_REMOTE_LLM": "1"}
        with patch.dict("os.environ", env, clear=False), patch.object(agent, "LLM_PROVIDER", "gemini"):
            out = asyncio.run(go())
        self.assertEqual(out["message"]["content"], "ok")
        self.assertIn("generativelanguage.googleapis.com", seen["url"])
        self.assertTrue(seen["url"].endswith("/chat/completions"))
        self.assertEqual(seen["auth"], "Bearer test-key")
        self.assertIn("tools", seen["body"])

    def test_blocked_without_key(self):
        async def go():
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
                await agent._call_gemini(client, history()[:2], True)

        with patch.dict("os.environ", {"GEMINI_API_KEY": "", "ALLOW_REMOTE_LLM": "1"}, clear=False),                 patch.object(agent, "LLM_PROVIDER", "gemini"):
            with self.assertRaises(RuntimeError):
                asyncio.run(go())


class RadarStaysLocalTest(unittest.TestCase):
    def test_radar_events_never_use_remote_provider(self):
        from unittest.mock import AsyncMock
        with patch.object(agent, "LLM_PROVIDER", "gemini"),                 patch.object(agent, "_call_ollama", new=AsyncMock(return_value={"message": {"content": "local"}})) as local,                 patch.object(agent, "_call_gemini", new=AsyncMock()) as remote:
            async def go():
                agent._FORCE_LOCAL.set(True)
                return await agent._call_llm(None, history()[:2], True)
            out = asyncio.run(go())
        self.assertEqual(out["message"]["content"], "local")
        local.assert_awaited_once()
        remote.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
