import abc
import json
import typing
import concurrent.futures
import traceback

import openai
from openai.resources.chat.completions.completions import ChatCompletionStreamManager
from openai.types.chat.chat_completion import ChatCompletion
from openai.types.chat.parsed_chat_completion import ParsedChatCompletion
from openai.types.chat.chat_completion_tool_message_param import (
    ChatCompletionToolMessageParam,
)
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
)
from openai.types.chat.chat_completion_message_function_tool_call import Function

from .client import (
    ModelLike,
    ResponseFormatT,
    Input,
    create_client_for_model,
    create_messages,
)
from .governor import TokenGovernor, EstimatedCostExceedsMaxCostError
from .tools import FunctionTool, execute_tools


# Type aliases for commonly used types
_MessagesList = list[ChatCompletionToolMessageParam]
_ToolsList = list[FunctionTool] | openai.NotGiven
_Governor = TokenGovernor | openai.NotGiven
_ToolChoice = (
    typing.Literal["auto", "none", "required"] | str | FunctionTool | openai.NotGiven
)
_MaxTurns = int | openai.NotGiven
_Instructions = str | openai.NotGiven
_ResponseFormat = type[ResponseFormatT] | openai.NotGiven


class StreamEventHandler(abc.ABC):

    def on_chunk(self, chunk: ChatCompletionChunk) -> None: ...

    def on_content_delta(self, delta: str) -> None: ...

    def on_content_done(self, content: str) -> None: ...

    def on_refusal_delta(self, delta: str) -> None: ...

    def on_refusal_done(self, refusal: str) -> None: ...

    def on_tool_call_function_arguments_delta(
        self,
        name: str,
        index: int,
        arguments: str,
        arguments_delta: str,
    ) -> None: ...

    def on_tool_call_function_arguments_done(
        self,
        name: str,
        index: int,
        arguments: str,
    ) -> None: ...

    def on_logprobs_content_delta(self, logprobs: str) -> None: ...

    def on_logprobs_content_done(self) -> None: ...

    def on_logprobs_refusal_delta(self, logprobs: str) -> None: ...

    def on_logprobs_refusal_done(self) -> None: ...

    def on_stream_end(self) -> None: ...


# Additional type alias that depends on StreamEventHandler
_EventHandler = StreamEventHandler | openai.NotGiven


class _StreamingToolManager:
    def __init__(
        self,
        tools: list[FunctionTool] | openai.NotGiven = openai.NOT_GIVEN,
        max_workers: int = 4,
    ):
        self.final_tool_calls = {}
        self.tool_results = {}
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        self.tool_map = {tool.name: tool for tool in tools} if tools else {}

    def process_chunk(self, chunk: ChatCompletionChunk):
        if not chunk.choices or not chunk.choices[0].delta:
            return chunk

        delta = chunk.choices[0].delta
        if not hasattr(delta, "tool_calls") or not delta.tool_calls:
            return chunk

        for tool_call in delta.tool_calls:
            index = tool_call.index

            if index not in self.final_tool_calls:
                self.final_tool_calls[index] = tool_call

            if tool_call.function and tool_call.function.arguments:
                self.final_tool_calls[
                    index
                ].function.arguments += tool_call.function.arguments
                self._check_and_execute_tool_call(index)

        return chunk

    def _check_and_execute_tool_call(self, index):
        tool_call = self.final_tool_calls[index]

        if (
            tool_call.id
            and tool_call.function
            and tool_call.function.name
            and tool_call.function.arguments
        ):

            try:
                json.loads(tool_call.function.arguments)
                self._execute_tool_async(tool_call)

            except json.JSONDecodeError:
                ...

    def _execute_tool_async(self, tool_call):
        def execute():
            print("firing tool", tool_call.function.name)
            try:
                tool_name = tool_call.function.name
                if tool_name not in self.tool_map:
                    return

                tool = self.tool_map[tool_name]
                results = execute_tools([tool], [tool_call])
                self.tool_results[tool_call.id] = results

            except Exception as e:
                traceback.print_exception(e)
                self.tool_results[tool_call.id] = [
                    {
                        "tool_call_id": tool_call.id,
                        "role": "tool",
                        "content": f"Error: {str(e)}",
                    }
                ]

        self.executor.submit(execute)

    def _execute_tool_async_from_event(self, event, tool_call_id):
        # Create tool call from event data
        tool_call = ChatCompletionMessageToolCall(
            id=tool_call_id,
            type="function",
            function=Function(
                name=event.name,
                arguments=event.arguments,
            ),
        )

        # Store the tool call
        self.final_tool_calls[event.index] = tool_call

        # Execute the tool
        self._execute_tool_async(tool_call)

    def get_completed_tool_results(self):
        results = []
        for tool_call in self.final_tool_calls.values():
            if tool_call.id in self.tool_results:
                results.extend(self.tool_results[tool_call.id])

        return results

    def execute_all_tools(self):
        for tool_call in self.final_tool_calls.values():
            self._execute_tool_async(tool_call)

    def cleanup(self):
        self.executor.shutdown(wait=True)


class _CustomStreamManager(ChatCompletionStreamManager[ResponseFormatT]):
    def __init__(self, generator):
        self._generator = generator

    def __iter__(self):
        return self._generator()

    def __aiter__(self):
        raise NotImplementedError("Async iteration not supported")


def _get_model_and_kwargs(
    model: ModelLike,
    kwargs: dict[str, typing.Any] | None = None,
) -> tuple[str, dict[str, typing.Any]]:
    if isinstance(model, str):
        return (model, kwargs or {})

    _kwargs = kwargs or {}
    _kwargs.update(model.kwargs)
    return (model.model, _kwargs)


def _prepare_args(
    model: ModelLike,
    input: Input,
    instructions: _Instructions = openai.NOT_GIVEN,
    **kwargs,
) -> tuple[openai.OpenAI, str, _MessagesList, dict[str, typing.Any]]:
    client = create_client_for_model(model)
    model, kwargs = _get_model_and_kwargs(model, kwargs)
    messages = create_messages(input, instructions)
    return (client, model, messages, kwargs)


def _check_cost_limit(governor: TokenGovernor, model: str, messages: list):
    if not governor or not governor.raise_on_exceeds_max_cost:
        return

    estimated_cost = governor.estimate_cost(model, messages)
    if governor.total_cost + estimated_cost > governor.max_cost:
        raise EstimatedCostExceedsMaxCostError(
            estimated_cost=estimated_cost,
            governor=governor,
        )


def _should_continue_tool_loop(turn: int, max_turns: _MaxTurns) -> bool:
    return turn <= (max_turns or float("inf"))


def _update_tool_choice(tool_choice, turn: int):
    if tool_choice not in ("auto", openai.NOT_GIVEN) and turn > 1:
        return "auto"

    return tool_choice


def _create_tool_call_messages(message, tool_calls):
    return {
        "role": "assistant",
        "content": message.content,
        "tool_calls": [
            {
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                },
            }
            for tool_call in tool_calls
        ],
    }


def _execute_tool_loop(
    fn: (
        typing.Callable[..., ChatCompletion]
        | typing.Callable[..., ParsedChatCompletion]
    ),
    *,
    model: str,
    messages: _MessagesList,
    tools: _ToolsList = openai.NOT_GIVEN,
    tool_choice: _ToolChoice = openai.NOT_GIVEN,
    max_turns: _MaxTurns = openai.NOT_GIVEN,
    governor: _Governor = openai.NOT_GIVEN,
    tool_workers: int = 4,
    **kwargs,
) -> ChatCompletion | ParsedChatCompletion:
    turn = 0
    tools_schema = [tool.schema for tool in tools] if tools else None

    while _should_continue_tool_loop(turn := turn + 1, max_turns):
        current_tool_choice = _update_tool_choice(tool_choice, turn)
        _check_cost_limit(governor, model, messages)

        response = fn(
            model=model,
            messages=messages,
            tools=tools_schema,
            tool_choice=current_tool_choice,
            **kwargs,
        )

        if governor:
            governor.track_response(response)

        message = response.choices[0].message
        if not (hasattr(message, "tool_calls") and message.tool_calls):
            messages.append(message)
            return response

        tool_calls = message.tool_calls
        tool_manager = _StreamingToolManager(tools, tool_workers)

        try:
            for i, tool_call in enumerate(tool_calls):
                tool_manager.final_tool_calls[i] = tool_call

            tool_manager.execute_all_tools()
            tool_manager.executor.shutdown(wait=True)
            tool_results = tool_manager.get_completed_tool_results()

            messages.append(_create_tool_call_messages(message, tool_calls))
            messages.extend(tool_results)

        finally:
            tool_manager.cleanup()


def _process_stream_chunk(chunk, tool_manager, content_buffer, tool_calls_buffer):
    processed_chunk = tool_manager.process_chunk(chunk)

    if not processed_chunk.choices or not processed_chunk.choices[0].delta:
        return processed_chunk, content_buffer, tool_calls_buffer, False

    delta = processed_chunk.choices[0].delta
    has_tool_calls = False

    if delta.content:
        content_buffer += delta.content

    if hasattr(delta, "tool_calls") and delta.tool_calls:
        tool_calls_buffer.extend(delta.tool_calls)
        has_tool_calls = True

    return processed_chunk, content_buffer, tool_calls_buffer, has_tool_calls


def _collect_all_tool_calls(tool_manager):
    return list(tool_manager.final_tool_calls.values())


def _handle_tool_calls_completion(tool_manager, content_buffer, messages):
    # Only execute tools if they haven't been executed yet during streaming
    # Check if any tools have results - if not, execute them
    if not tool_manager.tool_results:
        tool_manager.execute_all_tools()

    tool_manager.executor.shutdown(wait=True)
    all_tool_calls = _collect_all_tool_calls(tool_manager)

    if not all_tool_calls:
        return False

    tool_results = tool_manager.get_completed_tool_results()

    assistant_message = {
        "role": "assistant",
        "content": content_buffer,
        "tool_calls": all_tool_calls,
    }

    messages.append(assistant_message)
    messages.extend(tool_results)

    return True


def _execute_stream_loop(
    fn: typing.Callable[..., ChatCompletionStreamManager[ResponseFormatT]],
    *,
    model: str,
    messages: _MessagesList,
    tools: _ToolsList = openai.NOT_GIVEN,
    tool_choice: _ToolChoice = openai.NOT_GIVEN,
    tool_workers: int = 4,
    max_turns: _MaxTurns = openai.NOT_GIVEN,
    governor: _Governor = openai.NOT_GIVEN,
    **kwargs,
) -> ChatCompletionStreamManager[ResponseFormatT]:
    turn = 0
    tools_schema = [tool.schema for tool in tools] if tools else None

    def create_streaming_generator():
        nonlocal turn, messages
        current_tool_choice = tool_choice

        while _should_continue_tool_loop(turn := turn + 1, max_turns):
            current_tool_choice = _update_tool_choice(tool_choice, turn)
            _check_cost_limit(governor, model, messages)

            tool_manager = _StreamingToolManager(tools, tool_workers)

            try:
                stream = fn(
                    model=model,
                    messages=messages,
                    tools=tools_schema,
                    tool_choice=current_tool_choice,
                    stream=True,
                    **kwargs,
                )

                content_buffer = ""
                tool_calls_buffer = []
                has_tool_calls = False

                for chunk in stream:
                    if governor:
                        ...

                    (
                        processed_chunk,
                        content_buffer,
                        tool_calls_buffer,
                        chunk_has_tool_calls,
                    ) = _process_stream_chunk(
                        chunk,
                        tool_manager,
                        content_buffer,
                        tool_calls_buffer,
                    )

                    has_tool_calls = has_tool_calls or chunk_has_tool_calls
                    yield processed_chunk

                if has_tool_calls or tool_manager.final_tool_calls:
                    if _handle_tool_calls_completion(
                        tool_manager, content_buffer, messages
                    ):
                        continue

                final_message = {
                    "role": "assistant",
                    "content": content_buffer,
                }

                messages.append(final_message)
                break

            finally:
                ...

    return _CustomStreamManager(create_streaming_generator)


def _execute_stream_events(
    fn,
    *,
    model: str,
    messages: _MessagesList,
    tools: _ToolsList = openai.NOT_GIVEN,
    tool_choice: _ToolChoice = openai.NOT_GIVEN,
    tool_workers: int = 4,
    event_handler: _EventHandler = openai.NOT_GIVEN,
    max_turns: _MaxTurns = openai.NOT_GIVEN,
    governor: _Governor = openai.NOT_GIVEN,
    **kwargs,
):
    tools_schema = [tool.schema for tool in tools] if tools else openai.NOT_GIVEN

    turn = 0
    while _should_continue_tool_loop(turn := turn + 1, max_turns):
        current_tool_choice = _update_tool_choice(tool_choice, turn)
        _check_cost_limit(governor, model, messages)

        tool_manager = _StreamingToolManager(tools, tool_workers)
        content_buffer = ""
        has_tool_calls = False
        tool_call_ids = {}  # Track tool call IDs by index

        try:
            with fn(
                model=model,
                messages=messages,
                tools=tools_schema,
                tool_choice=current_tool_choice,
                **kwargs,
            ) as stream:
                for event in stream:
                    match event.type:
                        case "chunk":
                            if event_handler:
                                event_handler.on_chunk(event)

                            # Extract tool call IDs from chunk snapshot
                            if (
                                hasattr(event, "snapshot")
                                and event.snapshot
                                and event.snapshot.choices
                            ):
                                choice = event.snapshot.choices[0]
                                if (
                                    hasattr(choice, "message")
                                    and choice.message
                                    and choice.message.tool_calls
                                ):
                                    for tool_call in choice.message.tool_calls:
                                        tool_call_ids[tool_call.index] = tool_call.id

                            _event: ChatCompletionChunk = event
                            yield _event  # behave like a stream by yielding the raw chunk

                        case "content.delta":
                            if event_handler:
                                event_handler.on_content_delta(event.delta)

                        case "content.done":
                            content_buffer = event.content

                            if event_handler:
                                event_handler.on_content_done(event.content)

                        case "refusal.delta":
                            if event_handler:
                                event_handler.on_refusal_delta(event.delta)

                        case "refusal.done":
                            if event_handler:
                                event_handler.on_refusal_done(event.refusal)

                        case "tool_calls.function.arguments.delta":
                            has_tool_calls = True

                            if event_handler:
                                event_handler.on_tool_call_function_arguments_delta(
                                    event.name,
                                    event.index,
                                    event.arguments,
                                    event.arguments_delta,
                                )

                        case "tool_calls.function.arguments.done":
                            has_tool_calls = True
                            # Get the tool call ID for this index
                            tool_call_id = tool_call_ids.get(event.index)
                            if tool_call_id:
                                tool_manager._execute_tool_async_from_event(
                                    event, tool_call_id
                                )

                            if event_handler:
                                event_handler.on_tool_call_function_arguments_done(
                                    event.name,
                                    event.index,
                                    event.arguments,
                                )

                        case "logprobs.content.delta":
                            if event_handler:
                                event_handler.on_logprobs_content_delta(event.delta)

                        case "logprobs.content.done":
                            if event_handler:
                                event_handler.on_logprobs_content_done()

                        case "logprobs.refusal.delta":
                            if event_handler:
                                event_handler.on_logprobs_refusal_delta(event.delta)

                        case "logprobs.refusal.done":
                            if event_handler:
                                event_handler.on_logprobs_refusal_done()

            # Wait for all tool executions to complete
            if has_tool_calls:
                tool_manager.executor.shutdown(wait=True)
                tool_results = tool_manager.get_completed_tool_results()

                if tool_results:
                    assistant_message = {
                        "role": "assistant",
                        "content": content_buffer,
                        "tool_calls": list(tool_manager.final_tool_calls.values()),
                    }

                    messages.append(assistant_message)
                    messages.extend(tool_results)
                    continue

            final_message = {
                "role": "assistant",
                "content": content_buffer,
            }

            messages.append(final_message)
            break

        finally:
            tool_manager.cleanup()


def create(
    model: ModelLike,
    input: Input,
    instructions: _Instructions = openai.NOT_GIVEN,
    tools: _ToolsList = openai.NOT_GIVEN,
    tool_choice: _ToolChoice = openai.NOT_GIVEN,
    tool_workers: int = 4,
    governor: _Governor = openai.NOT_GIVEN,
    **kwargs,
) -> ChatCompletion:
    client, model, messages, kwargs = _prepare_args(
        model, input, instructions, **kwargs
    )

    return _execute_tool_loop(
        fn=client.chat.completions.create,
        model=model,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        tool_workers=tool_workers,
        governor=governor,
        **kwargs,
    )


def stream(
    model: ModelLike,
    input: Input,
    instructions: _Instructions = openai.NOT_GIVEN,
    tools: _ToolsList = openai.NOT_GIVEN,
    tool_choice: _ToolChoice = openai.NOT_GIVEN,
    tool_workers: int = 4,
    governor: _Governor = openai.NOT_GIVEN,
    **kwargs,
) -> ChatCompletionStreamManager[ResponseFormatT]:
    client, model, messages, kwargs = _prepare_args(
        model, input, instructions, **kwargs
    )

    return _execute_stream_loop(
        fn=client.chat.completions.create,
        model=model,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        tool_workers=tool_workers,
        governor=governor,
        **kwargs,
    )


def stream_events(
    model: ModelLike,
    input: Input,
    instructions: _Instructions = openai.NOT_GIVEN,
    tools: _ToolsList = openai.NOT_GIVEN,
    tool_choice: _ToolChoice = openai.NOT_GIVEN,
    tool_workers: int = 4,
    response_format: _ResponseFormat = openai.NOT_GIVEN,
    event_handler: _EventHandler = openai.NOT_GIVEN,
    stream: bool = False,
    governor: _Governor = openai.NOT_GIVEN,
    **kwargs,
) -> typing.Generator[ChatCompletionChunk, None, None] | None:
    client, model, messages, kwargs = _prepare_args(
        model, input, instructions, **kwargs
    )

    event_stream = _execute_stream_events(
        fn=client.chat.completions.stream,
        model=model,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        tool_workers=tool_workers,
        response_format=response_format,
        event_handler=event_handler,
        governor=governor,
        **kwargs,
    )

    if stream:
        return iter(event_stream)

    for chunk in event_stream:
        pass


def parse(
    model: ModelLike,
    input: Input,
    instructions: _Instructions = openai.NOT_GIVEN,
    tools: _ToolsList = openai.NOT_GIVEN,
    tool_workers: int = 4,
    response_format: _ResponseFormat = openai.NOT_GIVEN,
    governor: _Governor = openai.NOT_GIVEN,
    **kwargs,
) -> ParsedChatCompletion[ResponseFormatT]:
    client, model, messages, kwargs = _prepare_args(
        model, input, instructions, **kwargs
    )

    return _execute_tool_loop(
        fn=client.chat.completions.parse,
        model=model,
        messages=messages,
        tools=tools,
        tool_workers=tool_workers,
        response_format=response_format,
        governor=governor,
        **kwargs,
    )
