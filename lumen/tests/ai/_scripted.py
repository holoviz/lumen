from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

TABLES = {"orders": "SELECT * FROM (VALUES ('north', 10), ('south', 20), ('north', 5)) AS t(region, amount)"}
DESCRIBE = [ToolCallPart("describe_table", {"table": "orders"}, tool_call_id="describe")]


class Scripted:
    """A FunctionModel answering with the given responses in turn, keeping the prompts it was sent."""

    def __init__(self, *responses):
        self.responses = list(responses)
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
