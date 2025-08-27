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


class _Handler(fking.completions.StreamEventHandler):

    def on_content_delta(self, delta: str) -> None:
        print(delta, end="", flush=True)


if __name__ == "__main__":
    rich.pretty.install()

    tools = [
        get_current_weather,
        get_server_status,
    ]

    instructions = "Show the weather, and then, like a tweeting-sensationalist, fashionista, give a fashion tip based on the weather."
    tools_schema = [tool.schema for tool in tools]

    print("Non-streaming w/tools:")
    response = fking.completions.create(
        model="gpt-4o-mini",
        input="What is the weather in New York City?",
        instructions=instructions,
        tools=tools,
    )

    text_response = response.choices[0].message.content
    print(text_response)

    print()
    print("Streaming response with tools:")

    response_stream_with_tools = fking.completions.stream(  # this is the same as completions.complete(stream=True)
        model="gpt-4o-mini",
        input="What's the weather like in New York?",
        instructions=instructions,
        tools=tools,
    )

    for chunk in response_stream_with_tools:
        text_content = chunk.choices[0].delta.content
        if text_content:
            print(text_content, end="", flush=True)

    print()
    print("Streaming response w/tools & event handler:")

    # let the event handler take care of stream events, no need to manually iterate over the stream
    # i plan on using this handler method for websocket communications for a web-chat app
    fking.completions.stream_events(
        model="gpt-4o-mini",
        input="What's the weather like in New York?",
        instructions=instructions,
        tools=tools,
        # stream=True,  # yield events like completions.stream() (which is different than completions.complete(stream=True))
        event_handler=_Handler(),
    )
