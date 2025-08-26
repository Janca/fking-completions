import typing

import pydantic
import rich.pretty

import fking.completions


class GetWeatherArgs(pydantic.BaseModel):
    location: str = pydantic.Field(
        ..., description="The city and state, e.g. San Francisco, CA"
    )
    unit: typing.Literal["celsius", "fahrenheit"] = pydantic.Field(
        default="fahrenheit", description="The unit of temperature"
    )


# Example 1: A tool with complex arguments defined by a Pydantic model.
@fking.completions.create_tool(
    name="get_current_weather",
    description="Get the current weather in a given location.",
    args_type=GetWeatherArgs,  # you can explicitly define the args type, but its not needed
    result_type=dict,  # can be used for some clever pydantic serialization
)
def get_current_weather(args: GetWeatherArgs):
    return {
        "location": args.location,
        "temperature": "72",
        "unit": args.unit,
        "forecast": ["sunny", "windy"],
    }


# Example 2: A tool with no arguments.
# Uses the docstring as the tool description.
@fking.completions.create_tool()
def get_server_status():
    """Checks the current health and status of the main server."""
    return {"status": "ok", "load": 0.34}


if __name__ == "__main__":
    rich.pretty.install()

    tools = [
        get_current_weather,
        get_server_status,
    ]

    tools_schema = [tool.schema for tool in tools]
    response = fking.completions.create(
        model="gpt-4o-mini",
        input="What is the server status?",
        tools=tools,
    )

    text_response = response.choices[0].message.content
    print(text_response)

    response = fking.completions.create(
        model="gemini-2.5-pro",
        input="What is the weather in Boston, MA?",
        instructions="Create an SVG weather icon source file for the returned weather data.",
        tools=tools,
    )

    text_response = response.choices[0].message.content
    print(text_response)
