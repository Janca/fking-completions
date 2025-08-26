import os
import typing

import dotenv

dotenv.load_dotenv(override=True)

EnvironmentGetT = typing.TypeVar("EnvironmentGetT")


def getenv(
    key: str,
    type: typing.Type[EnvironmentGetT] = str,
    default: EnvironmentGetT | None = None,
    required: bool = False,
) -> EnvironmentGetT:
    value = os.getenv(key)

    if value is None:
        if required:
            raise ValueError(f"Required environment variable '{key}' not found")

        return default

    try:
        return type(value)

    except (ValueError, TypeError) as e:
        raise ValueError(
            f"Failed to convert environment variable '{key}' to {type.__name__}: {e}"
        )
