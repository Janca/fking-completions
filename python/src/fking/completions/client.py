import dataclasses
import typing

import google.genai
import openai
import pydantic
import tiktoken

from openai import NotGiven, NOT_GIVEN
from openai.types.chat.chat_completion_tool_message_param import (
    ChatCompletionToolMessageParam,
)

from .environment import getenv

ResponseFormatT = typing.TypeVar("ResponseFormatT", bound=pydantic.BaseModel)
BaseModelT = typing.TypeVar("BaseModelT", bound=pydantic.BaseModel)
Input = (
    str
    | BaseModelT
    | ChatCompletionToolMessageParam
    | list[ChatCompletionToolMessageParam]
)

ModelType = typing.Literal["openai", "gemini"]


@dataclasses.dataclass
class AdvancedModel:
    model: str
    client: openai.OpenAI
    kwargs: dict[str, any]


ModelLike = str | AdvancedModel


def _get_client_type(model: str) -> ModelType:
    if model.startswith("gemini"):
        return "gemini"

    elif model.startswith(("gpt", "o1", "o3", "o4")):
        return "openai"

    else:
        raise ValueError(f"Unknown model: {model}")


def create_messages(
    input: Input,
    instructions: str | NotGiven = NOT_GIVEN,
) -> list[ChatCompletionToolMessageParam]:
    if isinstance(input, pydantic.BaseModel):
        input = input.model_dump_json()

    if isinstance(input, str):
        input = [{"role": "user", "content": input}]

    if isinstance(input, dict):
        input = [input]

    if isinstance(input, list) and instructions != NOT_GIVEN:
        if input[0]["role"] == "user":
            input.insert(0, {"role": "system", "content": instructions})

        else:
            input[0]["content"] = instructions

    return input


def create_client_for_model(
    model: ModelLike,
    fallback_localhost: bool | str = True,
) -> openai.OpenAI:
    if isinstance(model, AdvancedModel):
        return model.client

    model_type = _get_client_type(model)
    upper_model = model_type.upper()
    env_key = f"{upper_model}_API_KEY"

    api_key = getenv(env_key, required=True)
    if model_type == "openai":
        return openai.OpenAI(api_key=api_key)

    elif model_type == "gemini":
        return openai.OpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )

    elif fallback_localhost:
        if isinstance(fallback_localhost, str):
            base_url = fallback_localhost

        else:
            base_url = "http://localhost:1234/1"

        return openai.OpenAI(
            api_key="",
            base_url=base_url,
        )

    else:
        raise ValueError(f"Unknown model: {model}")


def is_openai_model(model: str) -> bool:
    return _get_client_type(model) == "openai"


def is_gemini_model(model: str) -> bool:
    return _get_client_type(model) == "gemini"


def count_tokens(text: str, model: str) -> int:
    if is_openai_model(model):
        try:
            if model.startswith("gpt-5"):  # until tiktoken supports gpt-5 natively
                encoding = tiktoken.get_encoding("o200k_base")

            else:
                encoding = tiktoken.encoding_for_model(model)

        except KeyError:
            raise ValueError(f"Encoding for model '{model}' not found.")

        tokens = encoding.encode(text)
        return len(tokens)

    elif is_gemini_model(model):
        gemini_api_key = getenv(
            "GEMINI_API_KEY",
            required=True,
        )

        google_client = google.genai.Client(api_key=gemini_api_key)
        return google_client.models.count_tokens(
            model=model,
            contents={"parts": [{"text": text}]},
        ).total_tokens

    raise ValueError(f"Invalid model: {model}")
