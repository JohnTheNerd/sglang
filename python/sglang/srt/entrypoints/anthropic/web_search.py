"""Translate Anthropic's hosted search blocks to local Qwen tool turns."""

import base64
import uuid

import orjson
from fastapi.responses import JSONResponse, StreamingResponse
from sglang.srt.entrypoints import web_search as web
from sglang.srt.entrypoints.anthropic.protocol import (
    AnthropicCustomTool,
    AnthropicMessage,
    AnthropicToolChoice,
    AnthropicWebSearchTool,
    ToolUseBlock,
)


def _cipher(key):
    # Scope opaque replay data to this provider key, across workers and restarts.
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    derive = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=b"sglang/anthropic/brave/replay/v1",
    )
    return Fernet(base64.urlsafe_b64encode(derive.derive(key.encode())))


def _restore(block, key):
    from cryptography.fernet import InvalidToken

    if isinstance(block.content, dict):
        return web.tool_output([], block.content.get("error_code", "unavailable"))
    hits = []
    for entry in block.content:
        try:
            raw = _cipher(key).decrypt(entry["encrypted_content"].encode())
            call_id, hit = orjson.loads(raw)
            if (
                call_id != block.tool_use_id
                or entry.get("url") != hit["url"]
                or entry.get("title") != hit["title"]
            ):
                raise InvalidToken
        except (InvalidToken, AttributeError, KeyError, ValueError, TypeError):
            raise ValueError("Invalid or expired web search result.") from None
        hits.append(hit)
    return web.tool_output(hits, None)


def _result_message(call_id, text):
    return AnthropicMessage(
        role="user",
        content=[dict(type="tool_result", tool_use_id=call_id, content=text)],
    )


def _replay(messages, key):
    # Split a public assistant turn at each hosted result. Only newly generated
    # calls are executable. Restoring history never contacts the search provider.
    for message in messages:
        if isinstance(message.content, str):
            yield message
            continue
        parts = []
        pending = set()
        for block in message.content:
            if block.type == "server_tool_use":
                if message.role != "assistant":
                    raise ValueError("server_tool_use requires an assistant message.")
                pending.add(block.id)
                parts.append(
                    ToolUseBlock(id=block.id, name=web.NAME, input=block.input)
                )
            elif block.type == "web_search_tool_result":
                if block.tool_use_id not in pending:
                    raise ValueError("Unmatched web_search_tool_result.")
                pending.remove(block.tool_use_id)
                if parts:
                    yield message.model_copy(update={"content": parts})
                    parts = []
                text = (
                    _restore(block, key) if key else web.tool_output([], "unavailable")
                )
                yield _result_message(block.tool_use_id, text)
            else:
                parts.append(block)
        if pending:
            raise ValueError("Missing web_search_tool_result.")
        if parts:
            yield message.model_copy(update={"content": parts})


def prepare(request):
    hosted = [t for t in request.tools or [] if isinstance(t, AnthropicWebSearchTool)]
    replay = any(
        b.type in ("server_tool_use", "web_search_tool_result")
        for m in request.messages
        if isinstance(m.content, list)
        for b in m.content
    )
    if not hosted and not replay:
        return request, None
    key = web.read_key()
    if replay:
        request = request.model_copy(
            update={"messages": list(_replay(request.messages, key))}
        )
    choice = request.tool_choice
    if (
        hosted
        and not key
        and choice
        and (
            (choice.type == "tool" and choice.name == web.NAME)
            or (choice.type == "any" and len(request.tools) == len(hosted))
        )
    ):
        raise ValueError("Web search is unavailable.")
    if (
        not hosted
        or not key
        or (
            choice
            and (
                choice.type == "none"
                or (choice.type == "tool" and choice.name != web.NAME)
            )
        )
    ):
        return request, None

    tool = hosted[0]
    others = [t for t in request.tools if t is not tool]
    if len(hosted) > 1 or any(t.name == web.NAME for t in others):
        raise ValueError("Duplicate web_search tool.")
    if tool.allowed_callers is not None and "direct" not in tool.allowed_callers:
        raise ValueError("Only direct web search is supported.")
    search = web.Search(
        key,
        limit=tool.max_uses,
        allowed=tool.allowed_domains,
        blocked=tool.blocked_domains,
        country=(tool.user_location or {}).get("country"),
    )
    function = AnthropicCustomTool(
        name=web.NAME, description=web.DESCRIPTION, input_schema=web.SCHEMA
    )
    return request.model_copy(update={"tools": [*others, function]}), search


def _result_block(cipher, call_id, hits, error):
    if error:
        content = dict(type="web_search_tool_result_error", error_code=error)
    else:
        content = [
            dict(
                type="web_search_result",
                url=hit["url"],
                title=hit["title"],
                encrypted_content=cipher.encrypt(orjson.dumps([call_id, hit])).decode(),
            )
            for hit in hits
        ]
    return dict(type="web_search_tool_result", tool_use_id=call_id, content=content)


def _citations(search, text, cipher):
    return [
        dict(
            type="web_search_result_location",
            title=hit["title"],
            url=hit["url"],
            cited_text=hit["snippet"][:150],
            encrypted_index=cipher.encrypt(orjson.dumps(hit["number"])).decode(),
        )
        for _, hit in search.citations(text)
    ]


def _hosted(block):
    return block.get("type") == "tool_use" and block.get("name") == web.NAME


async def serve(serving, request, raw, search):
    first = await serving._handle_messages(request, raw)
    if first.status_code >= 400:
        return first
    rounds = _rounds(serving, request, raw, search, first)
    if request.stream:
        return StreamingResponse(rounds, media_type="text/event-stream")
    async for response in rounds:
        return response


async def _stream_turn(response, state, offset, search, cipher):
    """Forward live deltas, recording only this turn for a possible continuation."""
    try:
        async for frame in response.body_iterator:
            evt = web.parse_event(frame)
            kind = evt["type"]
            if kind == "message_start":
                state["usage"] = evt["message"]["usage"].copy()
                if not offset:
                    yield frame
                continue
            if kind == "message_delta":
                state.update(evt["delta"])
                state["usage"].update(evt["usage"])
                continue
            if kind == "message_stop":
                continue
            if kind == "error":
                state["error"] = True
                yield frame
                return
            if "index" not in evt:
                yield frame
                continue
            evt["index"] += offset
            if kind == "content_block_start":
                block = evt["content_block"].copy()
                state["content"].append(block)
                arguments = []
                if _hosted(block):
                    block.update(
                        type="server_tool_use", id="srvtoolu_" + uuid.uuid4().hex
                    )
                    evt["content_block"] = block.copy()
            elif kind == "content_block_delta":
                delta = evt["delta"]
                if delta["type"] == "input_json_delta":
                    arguments.append(delta["partial_json"])
                for key in ("text", "thinking", "signature"):
                    if key in delta:
                        block[key] = block.get(key, "") + delta[key]
            elif kind == "content_block_stop":
                if arguments:
                    try:
                        block["input"] = orjson.loads("".join(arguments))
                    except ValueError:
                        block["input"] = {}
                if block["type"] == "text":
                    for citation in _citations(search, block["text"], cipher):
                        yield web.sse(
                            dict(
                                type="content_block_delta",
                                index=evt["index"],
                                delta=dict(type="citations_delta", citation=citation),
                            )
                        )
            yield web.sse(evt)
    finally:
        # The native disconnect task sleeps for two seconds before checking
        # for an abandoned request. A completed turn is already off the GPU.
        if "stop_reason" not in state and response.background is not None:
            await response.background()


async def _rounds(serving, request, raw, search, response):
    cipher = _cipher(search._key)
    content = []
    usage = {}
    remaining = request.max_tokens
    for turn in range(search.limit + 1):
        if response.status_code >= 400:
            if request.stream:
                yield web.sse(orjson.loads(response.body))
            else:
                yield response
            return
        if request.stream:
            state = {"content": []}
            async for evt in _stream_turn(
                response, state, len(content), search, cipher
            ):
                yield evt
            if state.get("error") or "stop_reason" not in state:
                return
        else:
            state = orjson.loads(response.body)
            for block in state["content"]:
                if _hosted(block):
                    block.update(
                        type="server_tool_use", id="srvtoolu_" + uuid.uuid4().hex
                    )
                if block["type"] == "text":
                    citations = _citations(search, block["text"], cipher)
                    if citations:
                        block["citations"] = citations

        for name, value in state["usage"].items():
            if isinstance(value, int):
                usage[name] = usage.get(name, 0) + value
        remaining -= state["usage"].get("output_tokens", 0)
        blocks = state["content"]
        content.extend(blocks)
        results = []
        assistant = []
        client_call = False
        for block in blocks:
            if block["type"] != "server_tool_use":
                assistant.append(block)
                client_call |= block["type"] == "tool_use"
                continue
            assistant.append({**block, "type": "tool_use"})
            query = (
                block["input"].get("query")
                if isinstance(block["input"], dict)
                else None
            )
            if state["stop_reason"] == "max_tokens":
                hits, error = [], "invalid_tool_input"
            else:
                hits, error = await search.run(query)
            result = _result_block(cipher, block["id"], hits, error)
            results.append(_result_message(block["id"], web.tool_output(hits, error)))
            if request.stream:
                yield web.sse(
                    dict(
                        type="content_block_start",
                        index=len(content),
                        content_block=result,
                    )
                )
                yield web.sse(dict(type="content_block_stop", index=len(content)))
            content.append(result)

        if (
            not results
            or turn == search.limit
            or client_call
            or remaining <= 0
            or state["stop_reason"] == "max_tokens"
        ):
            usage["server_tool_use"] = {
                "web_search_requests": search.requests,
                "web_fetch_requests": 0,
            }
            if results and not client_call and state["stop_reason"] != "max_tokens":
                state["stop_reason"] = "max_tokens" if remaining <= 0 else "end_turn"
            if request.stream:
                yield web.sse(
                    dict(
                        type="message_delta",
                        usage=usage,
                        delta=dict(
                            stop_reason=state["stop_reason"],
                            stop_sequence=state.get("stop_sequence"),
                        ),
                    )
                )
                yield web.sse({"type": "message_stop"})
            else:
                yield JSONResponse({**state, "content": content, "usage": usage})
            return

        tools = (
            [t for t in request.tools if t.name != web.NAME]
            if search.exhausted
            else request.tools
        )
        request = request.model_copy(
            update={
                "messages": [
                    *request.messages,
                    AnthropicMessage(role="assistant", content=assistant),
                    *results,
                ],
                "tool_choice": AnthropicToolChoice(
                    type="auto",
                    disable_parallel_tool_use=bool(
                        request.tool_choice
                        and request.tool_choice.disable_parallel_tool_use
                    ),
                ),
                "tools": tools,
                "max_tokens": remaining,
            }
        )
        response = await serving._handle_messages(request, raw)
