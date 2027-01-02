from pydantic_ai.messages import ModelResponse
from pydantic_ai.models.function import FunctionModel

TABLES = {
    "customers": "SELECT * FROM (VALUES (1, 'Ada', 'east'), (2, 'Bo', 'west'), (3, 'Cy', 'east')) AS t(customer_id, customer, region)",
    "orders": "SELECT * FROM (VALUES (101, 1, 30, 'paid'), (102, 1, 20, 'paid'), (103, 2, 40, 'cancelled')) AS t(order_id, customer_id, amount, status)",
}
BY_REGION = (
    "SELECT c.region, SUM(o.amount) AS total FROM orders o JOIN customers c "
    "ON o.customer_id = c.customer_id WHERE o.status = 'paid' GROUP BY c.region"
)
BAR = {"mark": "bar", "title": "Total by region", "encoding": {"x": {"field": "region", "type": "nominal"}, "y": {"field": "total", "type": "quantitative"}}}


def script(*responses):
    """A model answering each request with the next response, recording the requests it got."""
    requests = []

    def respond(messages, info):
        requests.append(messages[-1])
        return ModelResponse(parts=list(responses[len(requests) - 1]))

    return FunctionModel(respond, model_name="scripted"), requests


def bundle_of(tool: str) -> str | None:
    """The id of the on-demand bundle holding ``tool``, or None for a tool every request offers."""
    from lumen.agent.assistant import TOOL_BUNDLES

    return next((id for id, bundle in TOOL_BUNDLES.items() if tool in bundle.tools), None)


def with_loads(*steps):
    """
    Scripted ``(tool, args)`` steps with a load_tools call before the
    first call to a tool of each on-demand bundle, as a model makes one.
    """
    loaded, out = set(), []
    for step in steps:
        if isinstance(step, tuple) and (id := bundle_of(step[0])) is not None and id not in loaded:
            loaded.add(id)
            out.append(("load_tools", {"bundle": id}))
        out.append(step)
    return tuple(out)


def reachable(info) -> set[str]:
    """The tools a request offers, with those of each bundle it lists under "Tools on demand"."""
    from lumen.agent.assistant import ON_DEMAND_HEADER, TOOL_BUNDLES

    names = {tool.name for tool in info.function_tools}
    _, _, listed = (info.instructions or "").partition(ON_DEMAND_HEADER)
    for line in listed.splitlines():
        id, _, description = line.removeprefix("- ").partition(": ")
        if line.startswith("- ") and id in TOOL_BUNDLES:
            names |= {tool for tool in TOOL_BUNDLES[id].tools if tool in description}
    return names
