"""Brave-backed Responses web search for the non-Harmony frontend."""

import uuid

import orjson
from fastapi.responses import ORJSONResponse
from sglang.srt.entrypoints import web_search as web
from sglang.srt.entrypoints.openai.protocol import (
    PromptTokensDetails,
    ResponsesResponse,
    ResponseTool,
    UsageInfo,
)


def _is_search(item):
    return (
        item.get("type") == "function_call"
        and item.get("name") == web.NAME
        and not item.get("namespace")
    )


def _annotate(search, part):
    if part.get("type") != "output_text":
        return
    part["annotations"] = [
        dict(
            type="url_citation",
            start_index=m.start(),
            end_index=m.end(),
            title=source["title"],
            url=source["url"],
        )
        for m, source in search.citations(part["text"])
    ]


def _annotate_message(search, item):
    if item.get("type") == "message" and search.sources:
        for part in item.get("content", []):
            _annotate(search, part)


def _usage(data):
    return UsageInfo(
        prompt_tokens=data["input_tokens"],
        completion_tokens=data["output_tokens"],
        total_tokens=data["total_tokens"],
        reasoning_tokens=data["output_tokens_details"]["reasoning_tokens"],
        prompt_tokens_details=PromptTokensDetails(
            cached_tokens=data["input_tokens_details"]["cached_tokens"]
        ),
    )


async def serve(serving, request, raw):
    tools = [t for t in request.tools if not t.type.startswith("web_search")]
    choice = request.tool_choice
    search_tool = next(t for t in request.tools if t.type.startswith("web_search"))
    forced = isinstance(choice, dict) and choice.get("type") in (
        "web_search",
        "web_search_preview",
        search_tool.type,
    )
    if len(tools) + 1 != len(request.tools) or any(t.name == web.NAME for t in tools):
        return serving.create_error_response("Duplicate web_search tool", param="tools")
    if choice == "none" or (isinstance(choice, dict) and not forced):
        return await serving._create_responses(request, raw)

    options = search_tool.model_extra or {}
    key = web.read_key() if options.get("external_web_access", True) is True else None
    if not key:
        if forced or (choice == "required" and not tools):
            return serving.create_error_response(
                "Web search is unavailable.", param="tools"
            )
        # Retain the usual non-Harmony behavior when search is optional.
        return await serving._create_responses(request, raw)
    if request.background:
        return serving.create_error_response(
            "Web search requires a foreground request.", param="background"
        )
    filters = options.get("filters") or {}
    location = options.get("user_location") or {}
    if not isinstance(filters, dict) or not isinstance(location, dict):
        return serving.create_error_response("Invalid search options.", param="tools")
    try:
        search = web.Search(
            key,
            limit=request.max_tool_calls,
            allowed=filters.get("allowed_domains"),
            blocked=filters.get("blocked_domains"),
            country=location.get("country"),
            size=options.get("search_context_size"),
        )
    except ValueError as exc:
        return serving.create_error_response(str(exc), param="tools")

    tool = ResponseTool(
        type="function",
        name=web.NAME,
        description=web.DESCRIPTION,
        parameters=web.SCHEMA,
    )
    inner = request.model_copy(
        update={
            "tools": [*tools, tool],
            "store": False,
            "tool_choice": {"type": "function", "name": web.NAME} if forced else choice,
        }
    )
    first = await serving._create_responses(inner, raw)
    if isinstance(first, ORJSONResponse):
        return first
    events = _rounds(serving, request, raw, search, tools, inner, first)
    if request.stream:
        return events
    async for response in events:
        if isinstance(response, (ResponsesResponse, ORJSONResponse)):
            return response


async def _rounds(serving, request, raw, search, other_tools, inner, result):
    """Keep one response lifecycle across all engine turns."""
    output = []
    sequence = 0
    start = None
    history = (
        [{"role": "user", "content": request.input}]
        if isinstance(request.input, str)
        else list(request.input)
    )
    usage = UsageInfo(
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        reasoning_tokens=0,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=0),
    )

    def event(kind, **fields):
        nonlocal sequence
        fields.update(type=kind, sequence_number=sequence)
        sequence += 1
        return web.sse(fields)

    def public(data):
        nonlocal start
        if start is None:
            start = data["created_at"]
        data.update(
            id=request.request_id,
            created_at=start,
            store=request.store,
            tools=[t.model_dump(exclude_none=True) for t in request.tools],
            tool_choice=request.tool_choice,
            max_output_tokens=request.max_output_tokens,
        )

    for turn in range(search.limit + 1):
        search_ids = {}
        if isinstance(result, ORJSONResponse):
            if not request.stream:
                yield result
            else:
                yield event(
                    "error", code="server_error", message="Search continuation failed."
                )
            return
        if request.stream:
            data = None
            async for frame in result:
                payload = web.parse_event(frame)
                kind = payload.pop("type")
                if kind in ("response.created", "response.in_progress"):
                    if not output:
                        public(payload["response"])
                        yield event(kind, **payload)
                    continue
                if kind in (
                    "response.completed",
                    "response.failed",
                    "response.incomplete",
                ):
                    data = payload["response"]
                    continue
                index = payload.get("output_index")
                item = payload.get("item", {})
                if _is_search(item):
                    if kind == "response.output_item.added":
                        # Reserve the output index immediately. SDK accumulators
                        # append items in wire order, including parallel calls.
                        call_id = search_ids[index] = "ws_" + uuid.uuid4().hex
                        yield event(
                            kind,
                            output_index=index + len(output),
                            item=dict(
                                id=call_id,
                                type="web_search_call",
                                status="in_progress",
                                action=dict(type="search", query=""),
                            ),
                        )
                        yield event(
                            "response.web_search_call.in_progress",
                            item_id=call_id,
                            output_index=index + len(output),
                        )
                    continue
                if index in search_ids:
                    continue
                if index is not None:
                    payload["output_index"] += len(output)
                if search.sources and kind == "response.content_part.done":
                    _annotate(search, payload["part"])
                    for n, annotation in enumerate(
                        payload["part"].get("annotations", [])
                    ):
                        yield event(
                            "response.output_text.annotation.added",
                            item_id=payload["item_id"],
                            output_index=payload["output_index"],
                            content_index=payload["content_index"],
                            annotation_index=n,
                            annotation=annotation,
                        )
                _annotate_message(search, item)
                yield event(kind, **payload)
            if data is None:
                return
        else:
            data = result.model_dump()

        public(data)
        if data.get("usage"):
            current = _usage(data["usage"])
            usage.prompt_tokens += current.prompt_tokens
            usage.completion_tokens += current.completion_tokens
            usage.total_tokens += current.total_tokens
            usage.reasoning_tokens += current.reasoning_tokens
            usage.prompt_tokens_details.cached_tokens += (
                current.prompt_tokens_details.cached_tokens
            )
        remaining = request.max_output_tokens
        if remaining is not None:
            remaining -= usage.completion_tokens
        more = False
        client_call = False
        for local_index, item in enumerate(data["output"]):
            if not _is_search(item):
                _annotate_message(search, item)
                output.append(item)
                history.append(item)
                if item["type"] in (
                    "function_call",
                    "custom_tool_call",
                    "shell_call",
                    "tool_search_call",
                ):
                    client_call = True
                continue
            try:
                args = orjson.loads(item["arguments"])
            except (ValueError, TypeError):
                args = {}
            query = args.get("query") if isinstance(args, dict) else None
            query = query if isinstance(query, str) else ""
            action = dict(type="search", query=query, queries=[query])
            call = dict(
                id=search_ids.get(local_index) or "ws_" + uuid.uuid4().hex,
                type="web_search_call",
                status="in_progress",
                action=action,
            )
            index = len(output)
            if request.stream:
                yield event(
                    "response.web_search_call.searching",
                    item_id=call["id"],
                    output_index=index,
                )
            if data["status"] == "completed" and item.get("status") != "incomplete":
                hits, error = await search.run(query)
            else:
                hits, error = [], "invalid_tool_input"
            call["status"] = "failed" if error else "completed"
            if "web_search_call.action.sources" in (request.include or []):
                action["sources"] = [dict(type="url", url=s["url"]) for s in hits]
            output.append(call)
            if request.stream:
                if not error:
                    yield event(
                        "response.web_search_call.completed",
                        item_id=call["id"],
                        output_index=index,
                    )
                yield event("response.output_item.done", output_index=index, item=call)
            history.extend(
                [
                    item,
                    dict(
                        type="function_call_output",
                        call_id=item["call_id"],
                        output=web.tool_output(hits, error),
                    ),
                ]
            )
            more = True

        if (
            not more
            or turn == search.limit
            or client_call
            or data["status"] != "completed"
            or (remaining is not None and remaining <= 0)
        ):
            if (
                more
                and remaining is not None
                and remaining <= 0
                and data["status"] == "completed"
            ):
                data.update(
                    status="incomplete",
                    incomplete_details={"reason": "max_output_tokens"},
                )
            data.update(output=output, usage=usage)
            response = ResponsesResponse.model_validate(data)
            if serving.enable_response_store and request.store:
                async with serving.response_store_lock:
                    serving.response_store[response.id] = response
                    # The public item only contains an action and optional
                    # source URLs. Retain actual snippets for previous_response_id.
                    serving._store_history(
                        request.model_copy(update={"input": history}), []
                    )
            if raw is not None and hasattr(raw.state, "request_metadata"):
                raw.state.request_metadata.final_usage_info = usage
            if request.stream:
                yield event(
                    "response." + response.status, response=response.model_dump()
                )
            else:
                yield response
            return
        inner = inner.model_copy(
            update={
                "input": history.copy(),
                "tool_choice": "auto",
                "tools": other_tools if search.exhausted else inner.tools,
                "max_output_tokens": remaining,
                "request_id": "resp_" + uuid.uuid4().hex,
            }
        )
        result = await serving._create_responses(inner, raw)
