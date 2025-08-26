from openai import NotGiven, NOT_GIVEN
from openai.types.chat.chat_completion import ChatCompletion

from .client import Input, count_tokens, create_messages


class TokenGovernorError(ValueError):
    def __init__(self, message: str):
        super().__init__(message)


class ExceedsMaxCostError(TokenGovernorError):
    def __init__(self, governor: "TokenGovernor", message: str | None = None):
        super().__init__(
            message=message
            or f"Max cost (${governor.max_cost:.2f}) exceeded (${governor.total_cost:.2f})."
        )


class EstimatedCostExceedsMaxCostError(TokenGovernorError):
    def __init__(
        self,
        estimated_cost: float,
        governor: "TokenGovernor",
        message: str | None = None,
    ):
        super().__init__(
            run_cost=estimated_cost,
            governor=governor,
            message=message
            or (
                f"API call $({estimated_cost:.2f}) would bring total to ${governor.total_cost + estimated_cost:.2f}, "
                f"exceeding max of ${governor.max_cost:.2f}."
            ),
        )


class TokenGovernor:
    _MODEL_PRICING = {
        # OpenAI Models
        "gpt-5": {"input": 1.25, "output": 10.00, "cached_input": 0.125},
        "gpt-5-mini": {"input": 0.25, "output": 2.00, "cached_input": 0.025},
        "gpt-5-nano": {"input": 0.05, "output": 0.40, "cached_input": 0.005},
        "gpt-4.1": {"input": 2.00, "output": 8.00, "cached_input": 0.50},
        "gpt-4.1-mini": {"input": 0.40, "output": 1.60, "cached_input": 0.10},
        "gpt-4.1-nano": {"input": 0.10, "output": 0.40, "cached_input": 0.025},
        "gpt-4o": {"input": 2.50, "output": 10.00, "cached_input": 1.25},
        "gpt-4o-2024-05-13": {"input": 5.00, "output": 15.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60, "cached_input": 0.075},
        "gpt-4-turbo": {"input": 10.00, "output": 30.00},
        "gpt-4": {"input": 30.00, "output": 60.00},
        "gpt-4-32k": {"input": 60.00, "output": 120.00},
        "o1": {"input": 15.00, "output": 60.00, "cached_input": 7.50},
        "o1-pro": {"input": 150.00, "output": 600.00},
        "o3": {"input": 2.00, "output": 8.00, "cached_input": 0.50},
        "o3-pro": {"input": 20.00, "output": 80.00},
        "o4-mini": {"input": 1.10, "output": 4.40, "cached_input": 0.28},
        "gpt-3.5-turbo-0125": {"input": 0.50, "output": 1.50},
        "gpt-3.5-turbo-instruct": {"input": 1.50, "output": 2.00},
        # Google Gemini Models
        "gemini-2.5-pro": {
            "input": {"<=200k": 1.25, ">200k": 2.50},
            "output": {"<=200k": 10.00, ">200k": 15.00},
            "cached_input": {"<=200k": 0.3125, ">200k": 0.625},
        },
        "gemini-2.5-flash": {"input": 0.30, "output": 2.50, "cached_input": 0.075},
        "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40, "cached_input": 0.025},
    }

    def __init__(
        self,
        max_cost: float = float("inf"),
        raise_on_exceeds_max_cost: bool = True,
    ):
        self.max_cost = max_cost
        self.total_cost = 0.0
        self.raise_on_exceeds_max_cost = raise_on_exceeds_max_cost

    def estimate_cost(
        self,
        model: str,
        input: Input,
        instructions: str | NotGiven = NOT_GIVEN,
    ) -> float:
        messages = create_messages(input, instructions)
        prompt_tokens = sum(
            count_tokens(message["content"], model)
            for message in messages
            if message.get("content")
        )

        return self._calculate_cost(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            cached_tokens=0,
        )

    def _calculate_cost(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> float:
        if model not in self._MODEL_PRICING:
            base_model = "-".join(model.split("-")[:2])

            if base_model in self._MODEL_PRICING:
                model = base_model

            else:
                raise ValueError(f"Pricing for model '{model}' not found.")

        pricing = self._MODEL_PRICING[model]
        cost = 0.0

        uncached_prompt_tokens = prompt_tokens - cached_tokens
        if isinstance(pricing["input"], dict):  # Tiered pricing for Gemini
            tier = ">200k" if prompt_tokens > 200000 else "<=200k"
            cost += (uncached_prompt_tokens / 1_000_000) * pricing["input"][tier]
            cost += (completion_tokens / 1_000_000) * pricing["output"][tier]

            if cached_tokens and "cached_input" in pricing:
                cost += (cached_tokens / 1_000_000) * pricing["cached_input"][tier]

        else:
            cost += (uncached_prompt_tokens / 1_000_000) * pricing["input"]
            cost += (completion_tokens / 1_000_000) * pricing["output"]

            if cached_tokens and "cached_input" in pricing:
                cost += (cached_tokens / 1_000_000) * pricing["cached_input"]

        return cost

    def track_usage(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        raise_on_exceeds_max_cost: bool | None = None,
    ) -> bool:
        if raise_on_exceeds_max_cost is None:
            raise_on_exceeds_max_cost = self.raise_on_exceeds_max_cost

        cost = self._calculate_cost(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        )

        self.total_cost += cost
        if raise_on_exceeds_max_cost and self.total_cost > self.max_cost:
            raise ExceedsMaxCostError(cost, self)

        return self.total_cost <= self.max_cost

    def track_response(
        self,
        response: ChatCompletion,
        raise_on_exceeds_max_cost: bool | None = None,
    ) -> bool:
        if response.usage is None:
            return True

        return self.track_usage(
            model=response.model,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            cached_tokens=response.usage.prompt_tokens_details.cached_tokens or 0,
            raise_on_exceeds_max_cost=raise_on_exceeds_max_cost,
        )

    def reset(self):
        self.total_cost = 0.0

    def raise_on_cost(self, cost: float | None = None):
        if cost is None:
            cost = self.max_cost

        if self.total_cost > cost:
            raise ExceedsMaxCostError(
                run_cost=self.total_cost,
                governor=self,
                message=f"Total cost (${self.total_cost:.2f}) exceeded maximum cost of ${cost:.2f}.",
            )
