import dataclasses
import functools
import inspect
import json
import typing

import pydantic

from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
)

FunctionArgsT = typing.TypeVar("FunctionArgsT", bound=pydantic.BaseModel)
FunctionResultT = typing.TypeVar("FunctionResultT", bound=pydantic.BaseModel)


class OpenAIToolFunction(typing.TypedDict):
    name: str
    description: str
    parameters: dict[str, any]


class OpenAITool(typing.TypedDict):
    type: typing.Literal["function"]
    function: OpenAIToolFunction


@dataclasses.dataclass
class FunctionTool:
    name: str
    description: str
    args_type: typing.Type[FunctionArgsT] | None
    result_type: typing.Type[FunctionResultT] | None
    fn: typing.Callable[[FunctionArgsT | None], FunctionResultT]
    schema: OpenAITool

    def __post_init__(self):
        functools.update_wrapper(self, self.fn)

    def __call__(self, args: FunctionArgsT | None = None):
        return self.fn(args) if self.args_type else self.fn()


# Decorator to create a tool function.
def create_tool(
    name: str | None = None,
    description: str | None = None,
    args_type: typing.Type[FunctionArgsT] | None = None,
    result_type: typing.Type[FunctionResultT] | None = None,
):
    def decorator(fn: typing.Callable) -> FunctionTool:
        _name = name or fn.__name__
        _description = description

        if _description is None:
            docstring = inspect.getdoc(fn)
            if docstring:
                _description = docstring.strip().split("\n")[0]

            else:
                raise ValueError(
                    f"Tool '{_name}' must have a description, either via the decorator "
                    "argument or a docstring."
                )

        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        _args_type: typing.Optional[typing.Type[pydantic.BaseModel]] = args_type
        _result_type: typing.Optional[typing.Type[pydantic.BaseModel]] = result_type

        # Auto-determine args_type if not provided
        if _args_type is None:
            if len(params) == 0:
                _args_type = None

            elif len(params) == 1:
                param = params[0]
                if inspect.isclass(param.annotation) and issubclass(
                    param.annotation,
                    pydantic.BaseModel,
                ):
                    _args_type = param.annotation

                else:
                    raise TypeError(
                        f"Tool function '{_name}' must use a Pydantic BaseModel for its "
                        f"single argument, but found type '{param.annotation.__name__}'."
                    )

            elif len(params) > 1:
                raise TypeError(
                    f"Tool function '{_name}' must accept 0 or 1 arguments, but it accepts {len(params)}."
                )

        # Auto-determine result_type if not provided
        if _result_type is None:
            return_annotation = sig.return_annotation
            if return_annotation != inspect.Signature.empty:
                if inspect.isclass(return_annotation) and issubclass(
                    return_annotation, pydantic.BaseModel
                ):
                    _result_type = return_annotation

        if _args_type:
            parameters_schema = _args_type.model_json_schema()

        else:
            parameters_schema = {
                "type": "object",
                "properties": {},
                "required": [],
            }

        parameters_schema["additionalProperties"] = False
        schema: OpenAITool = {
            "type": "function",
            "function": {
                "name": _name,
                "description": _description,
                "parameters": parameters_schema,
            },
            # "strict": True,
        }

        return FunctionTool(
            name=_name,
            description=_description,
            args_type=_args_type,
            result_type=_result_type,
            fn=fn,
            schema=schema,
        )

    return decorator


def execute_tool(
    tool: FunctionTool,
    tool_call: ChatCompletionMessageToolCall,
) -> dict[str, any]:
    args_type: typing.Type[FunctionArgsT] | None = tool.args_type

    try:
        args = (
            args_type.model_validate_json(tool_call.function.arguments)
            if args_type
            else None
        )

        result = tool(args)  # __call__ handles no-args case

        if hasattr(result, "model_dump_json"):
            content = result.model_dump_json()

        else:
            content = json.dumps(result)

    except Exception as e:
        content = f"Error: {str(e)}"

    return {
        "tool_call_id": tool_call.id,
        "role": "tool",
        "content": content,
    }


def execute_tools(
    tools: typing.Sequence[FunctionTool],
    tool_calls: typing.Sequence[ChatCompletionMessageToolCall],
) -> list[dict[str, any]]:
    tool_map = {tool.name: tool for tool in tools}

    return [
        execute_tool(tool_inst, tool_call)
        for tool_call in tool_calls
        if (tool_inst := tool_map.get(tool_call.function.name))
    ]
