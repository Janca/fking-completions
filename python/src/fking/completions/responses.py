import dataclasses
import typing

import openai

from openai import NotGiven, NOT_GIVEN
from openai.types.chat.chat_completion import ChatCompletion
from openai.types.chat.parsed_chat_completion import ParsedChatCompletion
from openai.types.chat.chat_completion_tool_message_param import (
    ChatCompletionToolMessageParam,
)

from .client import (
    ModelLike,
    ResponseFormatT,
    Input,
    create_client_for_model,
    create_messages,
)
from .governor import TokenGovernor, EstimatedCostExceedsMaxCostError
from .tools import FunctionTool, execute_tools


def _get_model_and_kwargs(
    model: ModelLike,
    kwargs: dict[str, any] | None = None,
) -> tuple[str, dict[str, any]]:
    if isinstance(model, str):
        return (model, kwargs or {})

    _kwargs = kwargs or {}
    _kwargs.update(model.kwargs)
    return (model.model, _kwargs)


def _prepare_args(
    model: ModelLike,
    input: Input,
    instructions: str | NotGiven = NOT_GIVEN,
    **kwargs,
) -> tuple[openai.OpenAI, str, list[ChatCompletionToolMessageParam], dict[str, any]]:
    client = create_client_for_model(model)
    model, kwargs = _get_model_and_kwargs(model, kwargs)
    messages = create_messages(input, instructions)

    return (
        client,
        model,
        messages,
        kwargs,
    )


def _execute_tool_loop(
    fn: (
        typing.Callable[..., ChatCompletion]
        | typing.Callable[..., ParsedChatCompletion]
    ),
    *,
    model: str,
    messages: list[ChatCompletionToolMessageParam],
    tools: list[FunctionTool] | NotGiven = NOT_GIVEN,
    tool_choice: (
        typing.Literal["auto", "none", "required"] | str | FunctionTool | NotGiven
    ) = NOT_GIVEN,
    max_turns: int | NotGiven = NOT_GIVEN,
    governor: TokenGovernor | NotGiven = NOT_GIVEN,
    **kwargs,
) -> ChatCompletion | ParsedChatCompletion:
    turn = 0
    tools_schema = [tool.schema for tool in tools] if tools else None
    while (turn := turn + 1) <= (max_turns or float("inf")):
        if tool_choice not in ("auto", NOT_GIVEN) and turn > 1:
            tool_choice = "auto"

        if governor and governor.raise_on_exceeds_max_cost:
            estimated_cost = governor.estimate_cost(model, messages)
            if governor.total_cost + estimated_cost > governor.max_cost:
                raise EstimatedCostExceedsMaxCostError(
                    estimated_cost=estimated_cost,
                    governor=governor,
                )

        response = fn(
            model=model,
            messages=messages,
            tools=tools_schema,
            tool_choice=tool_choice,
            **kwargs,
        )

        if governor:
            governor.track_response(response)

        message = response.choices[0].message
        if not (hasattr(message, "tool_calls") and message.tool_calls):
            return response

        tool_calls = message.tool_calls
        tool_results = execute_tools(tools, tool_calls)

        messages.append(
            {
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
            },
        )

        messages.extend(tool_results)


def create(
    model: ModelLike,
    input: Input,
    instructions: str | NotGiven = NOT_GIVEN,
    tools: list[FunctionTool] | NotGiven = NOT_GIVEN,
    governor: TokenGovernor | NotGiven = NOT_GIVEN,
    **kwargs,
) -> ChatCompletion:
    client, model, messages, kwargs = _prepare_args(
        model,
        input,
        instructions,
        **kwargs,
    )

    return _execute_tool_loop(
        fn=client.chat.completions.create,
        model=model,
        messages=messages,
        tools=tools,
        governor=governor,
        **kwargs,
    )


def parse(
    model: ModelLike,
    input: Input,
    instructions: str | NotGiven = NOT_GIVEN,
    tools: list[FunctionTool] | NotGiven = NOT_GIVEN,
    response_format: type[ResponseFormatT] | NotGiven = NOT_GIVEN,
    governor: TokenGovernor | NotGiven = NOT_GIVEN,
    **kwargs,
) -> ParsedChatCompletion[ResponseFormatT]:
    client, model, messages, kwargs = _prepare_args(
        model,
        input,
        instructions,
        **kwargs,
    )

    return _execute_tool_loop(
        fn=client.chat.completions.parse,
        model=model,
        messages=messages,
        tools=tools,
        response_format=response_format,
        governor=governor,
        **kwargs,
    )
