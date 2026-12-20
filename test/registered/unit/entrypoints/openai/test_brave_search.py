"""Exercise the Python endpoints and Qwen4 parser with synthetic model and HTTP output."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import orjson
from anthropic.types import Message, RawMessageStreamEvent
from openai.types.responses import Response, ResponseStreamEvent
from pydantic import TypeAdapter
from utils import engine_chunk, make_serving

from sglang.srt.entrypoints import web_search as web
from sglang.srt.entrypoints.anthropic.protocol import (
    AnthropicCountTokensRequest,
    AnthropicMessagesRequest,
)
from sglang.srt.entrypoints.anthropic.serving import AnthropicServing
from sglang.srt.entrypoints.openai.protocol import (
    MessageProcessingResult,
    ResponsesRequest,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CALL = (
    "<tool_call>\n<function=web_search>\n<parameter=query>\nlocal weather\n"
    "</parameter>\n</function>\n</tool_call>"
)
ANSWER = "Sunny [1]. Unknown [99]."
HIT = dict(
    title="Weather", url="https://news.example.org/sun", description="Sunny today."
)
ANT_TOOL = {"name": "web_search", "type": "web_search_20250305", "max_uses": 1}


def engine(*texts):
    serving = make_serving()
    serving.tool_call_parser = "qwen4"
    serving.tokenizer_manager.create_abort_task.return_value = None
    output = iter(texts)

    async def generate(*args, **kwargs):
        chunk = engine_chunk(next(output), completion_tokens=7, finish=True)
        chunk["index"] = 0
        chunk["meta_info"]["weight_version"] = "test"
        chunk["meta_info"]["finish_reason"]["matched"] = 2
        yield chunk

    serving.tokenizer_manager.generate_request.side_effect = generate
    return serving


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(web, "read_key", return_value="fake-test-key"))
        self.http = self.enterContext(
            patch.object(web, "brave_search", new_callable=AsyncMock)
        )
        self.http.return_value = ([HIT], None)

    def render(self, serving):
        return self.enterContext(
            patch.object(
                serving,
                "_apply_conversation_template",
                return_value=MessageProcessingResult(
                    prompt="Hello",
                    prompt_ids=[1, 2, 3],
                    image_data=None,
                    audio_data=None,
                    video_data=None,
                    modalities=[],
                    stop=[],
                ),
            )
        )

    def responses(self, stream):
        serving = engine(CALL, ANSWER)
        self.render(serving)
        request = ResponsesRequest(
            model="x",
            input="Weather?",
            store=False,
            stream=stream,
            tools=[{"type": "web_search"}],
            include=["web_search_call.action.sources"],
            max_tool_calls=1,
            max_output_tokens=48,
        )

        async def run():
            r = await serving.create_responses(request)
            if stream:
                events = [web.parse_event(e) async for e in r]
                validate = TypeAdapter(ResponseStreamEvent)
                for e in events:
                    validate.validate_python(e)
                kinds = [e["type"] for e in events]
                self.assertEqual(kinds.count("response.created"), 1)
                self.assertEqual(kinds[-1], "response.completed")
                self.assertEqual(
                    [e["sequence_number"] for e in events], list(range(len(events)))
                )
                self.assertIn("response.web_search_call.searching", kinds)
                self.assertIn("response.output_text.annotation.added", kinds)
                self.assertFalse(any("function_call" in kind for kind in kinds))
                self.assertEqual(
                    [
                        e["output_index"]
                        for e in events
                        if e["type"] == "response.output_item.done"
                    ],
                    [0, 1],
                )
                return events[-1]["response"]
            return r.model_dump()

        data = asyncio.run(run())
        Response.model_validate(data)
        self.assertEqual(data["tools"][0]["type"], "web_search")
        self.assertEqual(data["usage"]["output_tokens"], 14)
        self.assertEqual(data["output"][0]["type"], "web_search_call")
        self.assertEqual(
            data["output"][0]["action"]["sources"], [{"type": "url", "url": HIT["url"]}]
        )
        part = data["output"][1]["content"][0]
        (cite,) = part["annotations"]
        self.assertEqual(cite["url"], HIT["url"])
        self.assertEqual(part["text"][cite["start_index"] : cite["end_index"]], "[1]")
        self.assertEqual(self.http.await_count, 1)
        self.assertEqual(self.http.await_args.args[1]["q"], "local weather")
        self.assertNotIn("fake-test-key", str(data))
        self.assertEqual(
            serving.tokenizer_manager.generate_request.call_args.args[
                0
            ].sampling_params["max_new_tokens"],
            41,
        )

    def test_responses(self):
        self.responses(False)

    def test_responses_stream(self):
        self.responses(True)

    def messages(self, stream):
        serving = engine(CALL, ANSWER)
        self.render(serving)
        api = AnthropicServing(serving)
        request = AnthropicMessagesRequest(
            model="x",
            messages=[{"role": "user", "content": "Weather?"}],
            max_tokens=48,
            stream=stream,
            tools=[ANT_TOOL],
        )

        async def run():
            r = await api.handle_messages(request, None)
            self.assertEqual(r.status_code, 200, getattr(r, "body", None))
            if stream:
                events = [web.parse_event(e) async for e in r.body_iterator]
                validate = TypeAdapter(RawMessageStreamEvent)
                for e in events:
                    validate.validate_python(e)
                types = [e["type"] for e in events]
                self.assertEqual(types.count("message_start"), 1)
                self.assertEqual(types[-2:], ["message_delta", "message_stop"])
                self.assertEqual(
                    [e["index"] for e in events if e["type"] == "content_block_stop"],
                    [0, 1, 2],
                )
                self.assertIn(
                    "citations_delta",
                    [
                        e["delta"]["type"]
                        for e in events
                        if e["type"] == "content_block_delta"
                    ],
                )
                return [
                    e["content_block"]
                    for e in events
                    if e["type"] == "content_block_start"
                ], events[-2]["usage"]
            data = orjson.loads(r.body)
            Message.model_validate(data)
            self.assertEqual(data["stop_reason"], "end_turn")
            self.assertEqual(data["content"][-1]["citations"][0]["url"], HIT["url"])
            return data["content"], data["usage"]

        blocks, usage = asyncio.run(run())
        self.assertEqual(
            [b["type"] for b in blocks],
            ["server_tool_use", "web_search_tool_result", "text"],
        )
        self.assertEqual(blocks[0]["id"], blocks[1]["tool_use_id"])
        self.assertEqual(usage["server_tool_use"]["web_search_requests"], 1)
        self.assertEqual(usage["output_tokens"], 14)
        self.assertNotIn("fake-test-key", str(blocks))
        self.assertEqual(self.http.await_count, 1)
        if not stream:
            from sglang.srt.entrypoints.anthropic.web_search import prepare

            history = AnthropicMessagesRequest(
                model="x",
                max_tokens=48,
                messages=[
                    {"role": "assistant", "content": blocks},
                    {"role": "user", "content": "Next"},
                ],
            )
            replay, _ = prepare(history)
            self.assertIn("Sunny today", str(replay.messages))
            history.messages[0].content[1].content[0]["encrypted_content"] = "tampered"
            with self.assertRaises(ValueError):
                prepare(history)
            self.assertEqual(self.http.await_count, 1)

    def test_messages(self):
        self.messages(False)

    def test_messages_stream(self):
        self.messages(True)

    def test_count_tokens_does_not_execute(self):
        serving = engine()
        render = self.render(serving)
        request = AnthropicCountTokensRequest(
            model="x", messages=[{"role": "user", "content": "Hi"}], tools=[ANT_TOOL]
        )
        response = asyncio.run(
            AnthropicServing(serving).handle_count_tokens(request, None)
        )
        self.assertEqual(orjson.loads(response.body), {"input_tokens": 3})
        self.assertIn("web_search", str(render.call_args))
        self.http.assert_not_awaited()

    def test_mixed_tools_keep_client_calls(self):
        client_call = CALL.replace("web_search", "get_calendar")
        serving = engine(CALL + "\n" + client_call)
        self.render(serving)
        request = ResponsesRequest(
            model="x",
            input="Hi",
            stream=True,
            tools=[
                {"type": "web_search"},
                {"type": "function", "name": "get_calendar", "parameters": web.SCHEMA},
            ],
        )

        async def run():
            events = await serving.create_responses(request)
            return [web.parse_event(event) async for event in events]

        events = asyncio.run(run())
        added = [
            e["item"]["type"]
            for e in events
            if e["type"] == "response.output_item.added"
        ]
        self.assertEqual(added, ["web_search_call", "function_call"])
        self.assertEqual(events[-1]["response"]["output"][1]["name"], "get_calendar")
        self.http.assert_awaited_once()
        serving.tokenizer_manager.generate_request.assert_called_once()

    def test_optional_and_forced_without_key(self):
        serving = engine(ANSWER, ANSWER)
        self.render(serving)
        with patch.object(web, "read_key", return_value=None):
            request = ResponsesRequest(
                model="x", input="Hello", tools=[{"type": "web_search"}]
            )
            result = asyncio.run(serving.create_responses(request))
            self.assertEqual(result.output[0].content[0].text, ANSWER)
            request.tool_choice = {"type": "web_search"}
            self.assertEqual(
                asyncio.run(serving.create_responses(request)).status_code, 400
            )
            anthropic = AnthropicServing(serving)
            body = AnthropicMessagesRequest(
                model="x",
                max_tokens=32,
                tools=[ANT_TOOL],
                messages=[{"role": "user", "content": "Hello"}],
            )
            response = asyncio.run(anthropic.handle_messages(body, None))
            self.assertEqual(orjson.loads(response.body)["content"][0]["text"], ANSWER)
        self.http.assert_not_awaited()

    def test_no_opt_in_or_external_access(self):
        for options in (
            {},
            {"tools": [{"type": "web_search", "external_web_access": False}]},
            {"tools": [{"type": "web_search"}], "tool_choice": "none"},
            {
                "tools": [
                    {"type": "function", "name": "web_search", "parameters": web.SCHEMA}
                ]
            },
        ):
            serving = engine(CALL)
            self.render(serving)
            request = ResponsesRequest(model="x", input="Hello", **options)
            result = asyncio.run(serving.create_responses(request))
            self.assertEqual(result.status, "completed")
            if options.get("tools", [{}])[0].get("type") == "function":
                self.assertEqual(result.output[0].type, "function_call")
        self.http.assert_not_awaited()

    def test_preview_forced_and_failure(self):
        self.http.return_value = ([], "too_many_requests")
        serving = engine(CALL, "Could not search.")
        self.render(serving)
        request = ResponsesRequest(
            model="x",
            input="Weather?",
            tools=[{"type": "web_search_preview"}],
            tool_choice={"type": "web_search_preview"},
        )
        result = asyncio.run(serving.create_responses(request))
        self.assertEqual(result.output[0].type, "web_search_call")
        self.assertEqual(result.output[0].status, "failed")
        self.assertEqual(result.output[1].content[0].text, "Could not search.")
        self.http.assert_awaited_once()

    def test_anthropic_forced_error(self):
        self.http.return_value = ([], "too_many_requests")
        serving = engine(CALL, "Could not search.")
        self.render(serving)
        api = AnthropicServing(serving)
        request = AnthropicMessagesRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=32,
            tools=[ANT_TOOL],
            tool_choice={"type": "tool", "name": "web_search"},
        )
        result = asyncio.run(api.handle_messages(request, None))
        self.assertEqual(result.status_code, 200, result.body)
        data = orjson.loads(result.body)
        self.assertEqual(
            data["content"][1]["content"],
            {"type": "web_search_tool_result_error", "error_code": "too_many_requests"},
        )
        self.assertEqual(data["stop_reason"], "end_turn")
        self.http.assert_awaited_once()

    def test_filters_limits_errors(self):
        self.http.return_value = (
            [
                HIT,
                {**HIT, "url": "https://badexample.org"},
                {**HIT, "url": "file:///etc/passwd"},
            ],
            None,
        )
        search = web.Search("fake", limit=1, allowed=["example.org"])
        hits, error = asyncio.run(search.run("weather"))
        self.assertIsNone(error)
        self.assertEqual([h["url"] for h in hits], [HIT["url"]])
        self.assertEqual(asyncio.run(search.run("repeat")), ([], "max_uses_exceeded"))
        self.assertEqual(self.http.await_count, 1)
        self.http.side_effect = asyncio.TimeoutError("private")
        self.assertEqual(
            asyncio.run(web.Search("fake").run("query")), ([], "unavailable")
        )

    def test_stored_and_stateless_history(self):
        serving = engine(CALL, ANSWER, "Next", "Next")
        serving.enable_response_store = True
        rendered = self.render(serving)
        request = ResponsesRequest(
            model="x", input="Hi", tools=[{"type": "web_search"}]
        )
        result = asyncio.run(serving.create_responses(request))
        follow = ResponsesRequest(
            model="x", previous_response_id=result.id, input="Go on"
        )
        asyncio.run(serving.create_responses(follow))
        self.assertIn("Sunny today.", str(rendered.call_args))
        replay = ResponsesRequest(
            model="x",
            input=[
                {"role": "user", "content": "Hi"},
                *result.model_dump()["output"],
                {"role": "user", "content": "Go on"},
            ],
        )
        self.assertEqual(
            asyncio.run(serving.create_responses(replay)).status, "completed"
        )
        self.http.assert_awaited_once()

    def test_two_rounds_and_parallel_limit(self):
        serving = engine(CALL, CALL, ANSWER)
        self.render(serving)
        request = ResponsesRequest(
            model="x",
            input="Weather?",
            max_tool_calls=2,
            tools=[
                {
                    "type": "web_search",
                    "filters": {"allowed_domains": ["example.org/sun"]},
                }
            ],
        )
        response = asyncio.run(serving.create_responses(request))
        self.assertEqual(self.http.await_count, 2)
        self.assertEqual(response.usage.completion_tokens, 21)
        self.assertEqual(
            [i.type for i in response.output],
            ["web_search_call", "web_search_call", "message"],
        )
        self.http.reset_mock()
        serving = engine(CALL + "\n" + CALL, ANSWER)
        self.render(serving)
        request.max_tool_calls = 1
        response = asyncio.run(serving.create_responses(request))
        self.http.assert_awaited_once()
        self.assertEqual(response.output[1].status, "failed")

    def test_anthropic_does_not_execute_client_functions(self):
        for tools, choice in (
            ([{"name": "web_search", "input_schema": web.SCHEMA}], None),
            ([ANT_TOOL], {"type": "none"}),
        ):
            serving = engine(CALL)
            self.render(serving)
            request = AnthropicMessagesRequest(
                model="x",
                max_tokens=32,
                tools=tools,
                tool_choice=choice,
                messages=[{"role": "user", "content": "Hello"}],
            )
            r = asyncio.run(AnthropicServing(serving).handle_messages(request, None))
            self.assertEqual(r.status_code, 200)
            if not choice:
                self.assertEqual(orjson.loads(r.body)["content"][0]["type"], "tool_use")
        self.http.assert_not_awaited()


class TestTransport(unittest.TestCase):
    def test_brave_request(self):
        async def chunks(size):
            yield orjson.dumps({"web": {"results": [HIT]}})

        with patch.object(web.aiohttp, "ClientSession") as client:
            # aiohttp get() returns a context manager, not an async function.
            session = client.return_value.__aenter__.return_value = MagicMock()
            get = session.get
            reply = get.return_value.__aenter__.return_value = MagicMock()
            reply.status = 200
            reply.content.iter_chunked.side_effect = chunks
            hits, err = asyncio.run(web.Search("fake", country="ca").run("weather"))
            self.assertEqual(hits[0]["url"], HIT["url"])
            self.assertIsNone(err)
            self.assertEqual(
                get.call_args.args[0], "https://api.search.brave.com/res/v1/web/search"
            )
            self.assertFalse(get.call_args.kwargs["allow_redirects"])
            self.assertEqual(
                get.call_args.kwargs["headers"]["X-Subscription-Token"], "fake"
            )
            self.assertEqual(get.call_args.kwargs["params"]["country"], "CA")
            self.assertNotIn("fake", str(get.call_args.kwargs["params"]))
            for status, code in [
                (429, "too_many_requests"),
                (403, "unavailable"),
                (302, "unavailable"),
            ]:
                reply.status = status
                self.assertEqual(
                    asyncio.run(web.Search("fake").run("query")), ([], code)
                )


class TestKey(unittest.TestCase):
    def test_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "key"
            with patch.object(web, "KEY_FILE", path):
                self.assertIsNone(web.read_key())
                path.write_text("example\n")
                path.chmod(0o600)
                self.assertEqual(web.read_key(), "example")
                path.chmod(0o644)
                self.assertIsNone(web.read_key())
                path.chmod(0o600)
                path.write_text("")
                self.assertIsNone(web.read_key())
