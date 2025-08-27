# fking-completions
*a fking openai helper library*

A powerful Python library that simplifies working with OpenAI and Google Gemini APIs, providing a unified interface for chat completions, function calling, cost tracking, and more.

## Features

- **Multi-Provider Support**: Works with OpenAI and Google Gemini models
- **Function Calling**: Easy tool creation and execution with Pydantic models
- **Cost Tracking**: Built-in token governor for cost management
- **Unified Interface**: Consistent API across different model providers
- **Type Safety**: Full type hints and Pydantic integration
- **Flexible Input**: Support for strings, Pydantic models, and message arrays

## Installation

```bash
pip install fking-completions
```

## Quick Start

```python
import fking.completions

# Simple completion
response = fking.completions.create(
    model="gpt-4o-mini",
    input="Hello, how are you?",
)
print(response.choices[0].message.content)
```

## Core Functions

### `create(model, input, **kwargs)`

Creates a chat completion and returns the raw response.

**Parameters:**
- `model` (str | AdvancedModel): Model identifier or advanced model config
- `input` (str | BaseModel | dict | list): Input message(s)
- `instructions` (str, optional): System instructions
- `tools` (list[FunctionTool], optional): Tools for function calling
- `governor` (TokenGovernor, optional): Cost tracking governor
- `**kwargs`: Additional OpenAI API parameters (temperature, max_tokens, etc.)

### `parse(model, input, response_format, **kwargs)`

Creates a chat completion and parses the response into a Pydantic model.

**Parameters:**
- `model` (str | AdvancedModel): Model identifier or advanced model config
- `input` (str | BaseModel | dict | list): Input message(s)
- `response_format` (type[BaseModel]): Pydantic model for response parsing
- `instructions` (str, optional): System instructions
- `tools` (list[FunctionTool], optional): Tools for function calling
- `governor` (TokenGovernor, optional): Cost tracking governor
- `**kwargs`: Additional OpenAI API parameters

### `stream(model, input, **kwargs)`

Creates a streaming chat completion and returns an iterable of response chunks.

**Parameters:**
- `model` (str | AdvancedModel): Model identifier or advanced model config
- `input` (str | BaseModel | dict | list): Input message(s)
- `instructions` (str, optional): System instructions
- `tools` (list[FunctionTool], optional): Tools for function calling
- `governor` (TokenGovernor, optional): Cost tracking governor
- `**kwargs`: Additional OpenAI API parameters

### `stream_events(model, input, event_handler, **kwargs)`

Creates a streaming chat completion and handles events through a custom handler.

**Parameters:**
- `model` (str | AdvancedModel): Model identifier or advanced model config
- `input` (str | BaseModel | dict | list): Input message(s)
- `event_handler` (StreamEventHandler): Custom event handler instance
- `instructions` (str, optional): System instructions
- `tools` (list[FunctionTool], optional): Tools for function calling
- `governor` (TokenGovernor, optional): Cost tracking governor
- `**kwargs`: Additional OpenAI API parameters

## Streaming

### Basic Streaming

```python
# Stream response chunks
for chunk in fking.completions.stream(
    model="gpt-4o-mini",
    input="Tell me a story",
):
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### Event Handler Streaming

```python
class MyHandler(fking.completions.StreamEventHandler):
    def on_content_delta(self, delta: str) -> None:
        print(delta, end="", flush=True)

# Use custom event handler
fking.completions.stream_events(
    model="gpt-4o-mini",
    input="Tell me a story",
    event_handler=MyHandler(),
)
```

## Function Calling

### Creating Tools

```python
import pydantic
import fking.completions

class WeatherArgs(pydantic.BaseModel):
    location: str = pydantic.Field(..., description="City and state")
    unit: str = pydantic.Field(default="fahrenheit", description="Temperature unit")

@fking.completions.create_tool(
    name="get_weather",
    description="Get current weather for a location",
    args_type=WeatherArgs,
)
def get_weather(args: WeatherArgs):
    return {
        "location": args.location,
        "temperature": "72",
        "unit": args.unit,
        "forecast": ["sunny", "windy"]
    }

# Tool with no arguments (uses docstring)
@fking.completions.create_tool()
def get_server_status():
    """Check server health and status."""
    return {"status": "ok", "load": 0.34}
```

### Using Tools

```python
tools = [get_weather, get_server_status]

response = fking.completions.create(
    model="gpt-4o-mini",
    input="What's the weather in Boston?",
    tools=tools,
)
```

## Cost Tracking with TokenGovernor

```python
# Create governor with $10 max cost
governor = fking.completions.TokenGovernor(max_cost=10.0)

response = fking.completions.create(
    model="gpt-4o-mini",
    input="Generate a long story",
    governor=governor,
)

print(f"Total cost: ${governor.total_cost:.2f}")
```

### Governor Features

- **Cost Estimation**: `governor.estimate_cost(model, input)`
- **Usage Tracking**: `governor.track_response(response)`
- **Cost Reset**: `governor.reset()`
- **Manual Cost Check**: `governor.raise_on_cost(cost)`

## Advanced Model Configuration

```python
import openai

# Custom client configuration
client = openai.OpenAI(
    api_key="your-key",
    base_url="https://api.openai.com/v1",
)

advanced_model = fking.completions.AdvancedModel(
    model="gpt-4o-mini",
    client=client,
    kwargs={"temperature": 0.7, "max_tokens": 1000}
)

response = fking.completions.create(
    model=advanced_model,
    input="Hello world",
)
```

## Input Formats

### String Input
```python
response = fking.completions.create(
    model="gpt-4o-mini",
    input="Hello, world!",
)
```

### Pydantic Model Input
```python
class UserQuery(pydantic.BaseModel):
    question: str
    context: str

query = UserQuery(question="What is AI?", context="Educational context")
response = fking.completions.create(
    model="gpt-4o-mini",
    input=query,
)
```

### Message Array Input
```python
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"},
    {"role": "assistant", "content": "Hi there!"},
    {"role": "user", "content": "How are you?"},
]

response = fking.completions.create(
    model="gpt-4o-mini",
    input=messages,
)
```

## Environment Variables

Set these environment variables for API access:

```bash
# OpenAI
OPENAI_API_KEY=your_openai_key

# Google Gemini
GEMINI_API_KEY=your_gemini_key
```

## Supported Models

### OpenAI Models
- GPT-5 series: `gpt-5`, `gpt-5-mini`, `gpt-5-nano`
- GPT-4 series: `gpt-4o`, `gpt-4o-mini`, `gpt-4-turbo`, `gpt-4`
- O1 series: `o1`, `o1-pro`
- O3 series: `o3`, `o3-pro`
- O4 series: `o4-mini`
- GPT-3.5 series: `gpt-3.5-turbo-0125`, `gpt-3.5-turbo-instruct`

### Google Gemini Models
- `gemini-2.5-pro`
- `gemini-2.5-flash`
- `gemini-2.5-flash-lite`

## Error Handling

The library provides specific error types for cost management:

```python
from fking.completions import (
    TokenGovernorError,
    ExceedsMaxCostError,
    EstimatedCostExceedsMaxCostError,
)

try:
    response = fking.completions.create(
        model="gpt-4o-mini",
        input="Generate content",
        governor=TokenGovernor(max_cost=1.0),
    )
except ExceedsMaxCostError as e:
    print(f"Cost limit exceeded: {e}")
except EstimatedCostExceedsMaxCostError as e:
    print(f"Estimated cost too high: {e}")
```

## Examples

See `scripts/example.py` for complete usage examples including:
- Tool creation with complex arguments
- Multi-turn conversations
- Cost tracking
- Streaming responses with tools
- Different model providers

## Requirements

- Python 3.13+
- openai
- google-genai
- pydantic
- tiktoken
- rich (for examples)

## License

MIT License
