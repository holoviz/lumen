import copy

from pydantic_ai.messages import (
    ModelResponse, TextPart, ToolCallPart, UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel

TABLES = {"orders": "SELECT * FROM (VALUES ('north', 10), ('south', 20), ('north', 5)) AS t(region, amount)"}
DESCRIBE = [ToolCallPart("describe_table", {"table": "orders"}, tool_call_id="describe")]
BY_REGION = "SELECT region, SUM(amount) AS total FROM orders GROUP BY region ORDER BY region"

SPEC = {"mark": "bar", "encoding": {"x": {"field": "region", "type": "nominal"},
                                    "y": {"field": "total", "type": "quantitative"}}}

CHART_TURN = [
    DESCRIBE,
    [ToolCallPart("add_sql", {"source": "data", "name": "by_region", "sql": BY_REGION}, tool_call_id="sql")],
    [ToolCallPart("add_chart", {"data": "by_region", "name": "totals", "spec": SPEC}, tool_call_id="chart")],
    [TextPart("North 15, south 20.")],
]


class Scripted:
    """A FunctionModel answering with the given responses in turn, keeping the prompts it was sent."""

    def __init__(self, *responses):
        # A copy, so a tool that changes the arguments it is given leaves the shared turns alone
        self.responses = copy.deepcopy(list(responses))
        self.prompts: list[str] = []
        # Every request's whole message history, as sent
        self.requests: list[str] = []
        self.model = FunctionModel(self.respond, model_name="scripted")

    def respond(self, messages, info):
        self.requests.append(repr(messages))
        last = messages[-1]
        # The agent adds the dashboard as it is now to each prompt as a part of its own
        self.prompts += [
            part.content for part in last.parts
            if isinstance(part, UserPromptPart) and not part.content.startswith("[Dashboard now]")
        ]
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if callable(response):
            response = response(info)
        return ModelResponse(parts=list(response))
