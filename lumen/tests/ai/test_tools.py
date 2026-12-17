import asyncio
import threading

import pytest

try:
    import lumen.ai  # noqa
except ModuleNotFoundError:
    pytest.skip("lumen.ai could not be imported, skipping tests.", allow_module_level=True)

from panel.viewable import Viewable
from panel_material_ui import (
    Button, ChatAreaInput, Column, RadioBoxGroup,
)

from lumen.ai.coordinator import Coordinator
from lumen.ai.schemas import DocumentChunk, Metaset, TableCatalogEntry
from lumen.ai.tools import FunctionTool, MetadataLookup, define_tool
from lumen.ai.tools.clarification_llm_tool import make_clarification_llm_tool
from lumen.ai.tools.document_llm_tools import make_document_vector_llm_tools
from lumen.ai.vector_store import NumpyVectorStore
from lumen.config import SOURCE_TABLE_SEPARATOR
from lumen.sources.duckdb import DuckDBSource


def add(a: int, b: int) -> int:
    """
    Adds two integers

    Parameters
    ----------
    a : int
        Integer A
    b : int
        Integer B

    Returns
    -------
    int
        Result of addition
    """
    return a + b


@define_tool(
    requires=["a", "b"],
    provides=["c"],
    purpose="Add two numbers from context"
)
def add_from_context(a: int, b: int) -> int:
    """
    Adds two integers from context
    """
    return a + b


@define_tool(render_output=True)
def render_greeting() -> str:
    return "Hello from tool"


def test_function_tool_constructor():
    tool = FunctionTool(add)

    assert tool.name == "add"
    assert tool.purpose == "add: Adds two integers"


async def test_function_tool_requires():
    tool = FunctionTool(add, requires=["a", "b"])
    context = {"a": 1, "b": 3}
    views, out_context = await tool.respond([], context)
    assert views[0] == "add(a=1, b=3) returned: 4"


async def test_function_tool_define_tool_decorator():
    tool = FunctionTool(add_from_context)
    context = {"a": 2, "b": 5}
    views, out_context = await tool.respond([], context)
    assert tool.requires == ["a", "b"]
    assert tool.provides == ["c"]
    assert tool.purpose == "Add two numbers from context"
    assert out_context["c"] == 7
    assert views[0] == "add_from_context(a=2, b=5) returned: 7"


async def test_function_tool_define_tool_render_output():
    tool = FunctionTool(render_greeting)
    views, out_context = await tool.respond([], {})
    assert tool.render_output is True
    assert out_context == {}
    assert isinstance(views[0], Viewable)


async def test_function_tool_run_in_thread_keeps_event_loop_responsive():
    loop_ran = threading.Event()

    def wait_for_loop() -> bool:
        # Times out unless the event loop keeps running while this blocks
        return loop_ran.wait(timeout=1)

    async def set_from_loop():
        loop_ran.set()

    tool = FunctionTool(wait_for_loop, provides=["loop_ran"], run_in_thread=True)
    (_, out_context), _ = await asyncio.gather(tool.respond([], {}), set_from_loop())
    assert out_context["loop_ran"] is True


async def test_function_tool_run_in_thread_propagates_exceptions():
    def failing_fn():
        raise ValueError("Error in thread")

    tool = FunctionTool(failing_fn, run_in_thread=True)
    with pytest.raises(ValueError, match="Error in thread"):
        await tool.respond([], {})


async def test_function_tool_define_tool_run_in_thread():
    @define_tool(provides=["thread_id"], run_in_thread=True)
    def thread_id() -> int:
        return threading.get_ident()

    tool = FunctionTool(thread_id)
    _, out_context = await tool.respond([], {})
    assert tool.run_in_thread is True
    assert out_context["thread_id"] != threading.get_ident()


async def test_function_tool_runs_sync_function_on_loop_thread_by_default():
    def thread_id() -> int:
        return threading.get_ident()

    tool = FunctionTool(thread_id, provides=["thread_id"])
    _, out_context = await tool.respond([], {})
    assert tool.run_in_thread is False
    assert out_context["thread_id"] == threading.get_ident()


async def test_function_tool_ignores_step_title():
    tool = FunctionTool(add, requires=["a", "b"])
    context = {"a": 1, "b": 3}
    views, _ = await tool.respond([], context, step_title="Add numbers")
    assert views[0] == "add(a=1, b=3) returned: 4"


async def test_function_tool_forwards_step_title_when_accepted():
    def titled(step_title: str) -> str:
        """Echo the step title."""
        return step_title

    tool = FunctionTool(titled)
    views, _ = await tool.respond([], {}, step_title="My step")
    assert views[0] == "titled(step_title='My step') returned: My step"


async def test_function_tool_provides():
    tool = FunctionTool(add, requires=["a", "b"], provides=["c"])
    context = {"a": 1, "b": 3}
    views, out_context = await tool.respond([], context)
    assert out_context["c"] == 4


class TestVectorLookupToolUser:
    async def test_inherit_vector_store_all_tools_instantiated(self):
        # Create three separate vector stores
        vs1 = NumpyVectorStore()
        vs2 = NumpyVectorStore()
        vs3 = NumpyVectorStore()

        # Explicitly instantiate all tools with their own vector stores
        coordinator = Coordinator(
            tools=[
                MetadataLookup(vector_store=vs1),
            ]
        )

        # Get the tools
        table_tool = coordinator._tools["main"][0]

        # Verify they're the correct types
        assert isinstance(table_tool, MetadataLookup)

        # Each tool should have its own vector store that was passed in
        assert id(table_tool.vector_store) == id(vs1)


async def test_metadata_lookup_source_keeps_first_provenance():
    source = DuckDBSource(uri=":memory:", tables={"test_table": "SELECT 1 as id"})
    tool = MetadataLookup(vector_store=NumpyVectorStore())

    context_global = {"sources": [source], "provenance_chain": ["global"], "tables_metadata": {}}
    await tool.sync(context_global)

    context_exploration = {
        "sources": [source],
        "provenance_chain": ["global", "exploration_1"],
        "tables_metadata": {},
    }
    await tool.sync(context_exploration)

    entries = tool.vector_store.filter_by({"source": source.name, "type": "tables"})
    assert len(entries) == 1
    assert entries[0]["metadata"]["provenance_chain"] == ["global"]


async def test_metadata_lookup_second_sync_gives_its_context_the_table_metadata():
    """A reused Planner syncs each question's own fresh context into the same
    store. The source is already processed by then, so the sync is skipped,
    but the question still needs its tables_metadata: without it the catalog
    has no columns or descriptions and the planner sees no tables (#2492)."""
    source = DuckDBSource(
        uri=":memory:", tables={"weather": "SELECT 'A' AS city, 1.5 AS rain"}
    )
    store = NumpyVectorStore()
    tool = MetadataLookup(vector_store=store)

    first = {"vector_store": store, "source": source, "sources": [source]}
    await tool.sync(first)
    second = {"vector_store": store, "source": source, "sources": [source]}
    await tool.sync(second)

    slug = f"{source.name}{SOURCE_TABLE_SEPARATOR}weather"
    assert list(first["tables_metadata"]) == [slug]
    assert second["tables_metadata"] == first["tables_metadata"]
    # the vector store was not filled twice
    assert len(store.filter_by({"source": source.name, "type": "tables"})) == 1

    messages = [{"role": "user", "content": "What is the mean rain in weather?"}]
    _, outputs = await tool.respond(messages, second)
    entry = outputs["metaset"].catalog[slug]
    assert {column.name for column in entry.columns} == {"city", "rain"}


async def test_metadata_lookup_second_sync_only_adds_its_own_sources():
    """Only the sources a context asks about are copied into it."""
    store = NumpyVectorStore()
    tool = MetadataLookup(vector_store=store)
    a = DuckDBSource(uri=":memory:", tables={"a_table": "SELECT 1 AS x"})
    b = DuckDBSource(uri=":memory:", tables={"b_table": "SELECT 2 AS y"})
    await tool.sync({"sources": [a, b]})

    context = {"sources": [a]}
    await tool.sync(context)
    assert list(context["tables_metadata"]) == [f"{a.name}{SOURCE_TABLE_SEPARATOR}a_table"]


def _slug(source, table):
    return f"{source.name}{SOURCE_TABLE_SEPARATOR}{table}"


async def _catalog(tool, context, question="Show me every table"):
    _, outputs = await tool.respond([{"role": "user", "content": question}], context)
    return outputs["metaset"].catalog


async def test_metadata_lookup_forget_reads_the_source_in_full_again():
    source = DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS x"})
    store = NumpyVectorStore()
    tool = MetadataLookup(vector_store=store)
    await tool.sync({"sources": [source]})
    store.clear()
    MetadataLookup.forget(store)
    context = {"sources": [source]}
    await tool.sync(context)
    catalog = await _catalog(tool, context)
    assert [column.name for column in catalog[_slug(source, "t")].columns] == ["x"]


async def test_metadata_lookup_refreshes_a_source_whose_table_changed():
    source = DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS old_col"})
    store = NumpyVectorStore()
    tool = MetadataLookup(vector_store=store)
    await tool.sync({"vector_store": store, "sources": [source]})

    source.tables = {"t": "SELECT 1 AS new_col"}
    context = {"vector_store": store, "sources": [source]}
    await tool.sync(context)
    assert list(context["tables_metadata"][_slug(source, "t")]["columns"]) == ["new_col"]
    catalog = await _catalog(tool, context)
    assert [column.name for column in catalog[_slug(source, "t")].columns] == ["new_col"]
    assert len(store.filter_by({"source": source.name, "type": "tables"})) == 1


@pytest.mark.parametrize("change", ["exclude", "shrink", "replace"])
async def test_metadata_lookup_leaves_out_tables_the_source_no_longer_lists(change):
    source = DuckDBSource(
        uri=":memory:", tables={"a": "SELECT 1 AS old_col", "b": "SELECT 2 AS kept_col"}
    )
    source.describe("a", "secret_description_marker")
    store = NumpyVectorStore()
    tool = MetadataLookup(vector_store=store)
    first = {"vector_store": store, "sources": [source]}
    await tool.sync(first)
    assert _slug(source, "a") in await _catalog(tool, first)

    if change == "exclude":
        source.excluded_tables = ["a"]
        expected = {"b"}
    elif change == "shrink":
        source.tables = {"b": "SELECT 2 AS kept_col"}
        expected = {"b"}
    else:
        source.tables = {"b": "SELECT 2 AS kept_col", "c": "SELECT 3 AS new_col"}
        expected = {"b", "c"}
    assert set(source.get_tables()) == expected

    second = {"vector_store": store, "sources": [source]}
    await tool.sync(second)
    assert set(second["tables_metadata"]) == {_slug(source, t) for t in expected}
    catalog = await _catalog(tool, second)
    assert set(catalog) <= {_slug(source, t) for t in expected}
    shown = str([(entry.description, [column.name for column in entry.columns]) for entry in catalog.values()])
    assert "secret_description_marker" not in shown
    assert "old_col" not in shown
    assert {item["metadata"]["table_name"] for item in store.filter_by({"source": source.name})} == expected


async def test_metadata_lookup_does_not_give_a_source_another_same_named_sources_tables():
    store = NumpyVectorStore()
    tool = MetadataLookup(vector_store=store)
    old = DuckDBSource(name="shared", uri=":memory:", tables={"t": "SELECT 1 AS old_col"})
    await tool.sync({"vector_store": store, "sources": [old]})

    new = DuckDBSource(name="shared", uri=":memory:", tables={"t": "SELECT 1 AS new_col"})
    context = {"vector_store": store, "sources": [new]}
    await tool.sync(context)
    assert list(context["tables_metadata"]["shared" + SOURCE_TABLE_SEPARATOR + "t"]["columns"]) == ["new_col"]
    catalog = await _catalog(tool, context)
    assert [column.name for column in catalog["shared" + SOURCE_TABLE_SEPARATOR + "t"].columns] == ["new_col"]
    assert len(store.filter_by({"source": "shared"})) == 1


async def test_metadata_lookup_takes_the_first_of_two_same_named_sources():
    store = NumpyVectorStore()
    tool = MetadataLookup(vector_store=store)
    first = DuckDBSource(name="shared", uri=":memory:", tables={"t": "SELECT 1 AS old_col"})
    second = DuckDBSource(name="shared", uri=":memory:", tables={"t": "SELECT 1 AS new_col"})

    for _ in range(2):
        context = {"vector_store": store, "sources": [first, second]}
        await tool.sync(context)
        entry = (await _catalog(tool, context))[_slug(first, "t")]
        assert entry.source is first
        assert [column.name for column in entry.columns] == ["old_col"]
    assert len(store.filter_by({"source": "shared"})) == 1


async def test_metadata_lookup_question_edits_do_not_reach_the_next_question():
    source = DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS x"})
    source.describe("t", "original", columns={"x": "original column"})
    store = NumpyVectorStore()
    tool = MetadataLookup(vector_store=store)
    first = {"vector_store": store, "sources": [source]}
    await tool.sync(first)
    second = {"vector_store": store, "sources": [source]}
    await tool.sync(second)

    for context in (first, second):
        entry = context["tables_metadata"][_slug(source, "t")]
        entry["description"] = "edited"
        entry["columns"]["x"]["description"] = "edited column"

    third = {"vector_store": store, "sources": [source]}
    await tool.sync(third)
    entry = third["tables_metadata"][_slug(source, "t")]
    assert entry["description"] == "original"
    assert entry["columns"]["x"]["description"] == "original column"


async def test_metadata_lookup_exploration_finds_global_tables():
    """Tables stored at global provenance should be discoverable from an exploration context."""
    source = DuckDBSource(uri=":memory:", tables={"test_table": "SELECT 1 as id"})
    tool = MetadataLookup(vector_store=NumpyVectorStore())

    # Sync at global scope — tables get stored with provenance ['global']
    context = {
        "sources": [source],
        "provenance_chain": ["global"],
        "tables_metadata": {},
    }
    await tool.sync(context)

    # Query from an exploration context with longer provenance chain
    exploration_context = {
        "sources": [source],
        "provenance_chain": ["global", "exploration_123"],
        "tables_metadata": context["tables_metadata"],
    }
    messages = [{"role": "user", "content": "Show me test_table"}]
    _, outputs = await tool.respond(messages, exploration_context)
    metaset = outputs["metaset"]

    assert len(metaset.catalog) > 0, (
        "Exploration context should find global-scoped tables via provenance fallback"
    )
    slugs = list(metaset.catalog.keys())
    assert any("test_table" in s for s in slugs)


async def test_metadata_lookup_exploration_finds_global_tables_deeply_nested():
    """Provenance fallback should work even for deeply nested exploration chains."""
    source = DuckDBSource(uri=":memory:", tables={"sales": "SELECT 1 as revenue"})
    tool = MetadataLookup(vector_store=NumpyVectorStore())

    context = {
        "sources": [source],
        "provenance_chain": ["global"],
        "tables_metadata": {},
    }
    await tool.sync(context)

    # Three levels deep
    deep_context = {
        "sources": [source],
        "provenance_chain": ["global", "exploration_1", "exploration_2"],
        "tables_metadata": context["tables_metadata"],
    }
    messages = [{"role": "user", "content": "Show sales data"}]
    _, outputs = await tool.respond(messages, deep_context)
    metaset = outputs["metaset"]

    assert len(metaset.catalog) > 0, (
        "Deeply nested exploration should still find global-scoped tables"
    )


async def test_metadata_lookup_global_context_still_works():
    """Querying from global context should continue to work without fallback."""
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT 1 as id"})
    tool = MetadataLookup(vector_store=NumpyVectorStore())

    context = {
        "sources": [source],
        "provenance_chain": ["global"],
        "tables_metadata": {},
    }
    await tool.sync(context)

    messages = [{"role": "user", "content": "What data is available?"}]
    _, outputs = await tool.respond(messages, context)
    metaset = outputs["metaset"]

    assert len(metaset.catalog) > 0
    slugs = list(metaset.catalog.keys())
    assert any("orders" in s for s in slugs)


async def test_document_llm_tools_list_and_search():
    store = NumpyVectorStore()
    await store.add(
        [{"text": "penguins like cold water", "metadata": {"filename": "zoo.md", "type": "document"}}]
    )
    ctx: dict = {"document_vector_store": store}
    tools = make_document_vector_llm_tools(ctx)
    assert len(tools) == 2
    listed = tools[0].function(limit=10, offset=0)
    assert "zoo.md" in listed
    searched = await tools[1].function(query="penguins", top_k=3, min_similarity=-1.0)
    assert "cold water" in searched


class _DummyInterface:

    def __init__(self):
        self.objects = []

    def send(self, obj, **kwargs):
        self.objects.append(obj)


async def test_clarification_tool_requires_confirm_click_for_options():
    context: dict = {}
    interface = _DummyInterface()
    tool = make_clarification_llm_tool(interface=interface, context=context)

    task = asyncio.create_task(
        tool.function("Pick one", options=["Option A", "Option B"])
    )

    await asyncio.sleep(0.05)
    assert interface.objects
    layout = interface.objects[-1]
    assert isinstance(layout, Column)
    widget = layout[1]
    confirm = layout[2]
    assert isinstance(widget, RadioBoxGroup)
    assert isinstance(confirm, Button)
    assert confirm.icon == "check"

    widget.value = "Option A"
    await asyncio.sleep(0.2)
    assert not task.done()

    confirm.clicks += 1
    result = await asyncio.wait_for(task, timeout=1)
    assert result == "User provided following clarification: Option A"
    assert "clarification" not in context


async def test_clarification_tool_requires_confirm_click_for_text():
    context: dict = {}
    interface = _DummyInterface()
    tool = make_clarification_llm_tool(interface=interface, context=context)

    task = asyncio.create_task(tool.function("Describe preference"))

    await asyncio.sleep(0.05)
    layout = interface.objects[-1]
    assert isinstance(layout, Column)
    widget = layout[1]
    assert isinstance(widget, ChatAreaInput)
    assert len(layout) == 2

    widget.value = "   concise answers   "
    await asyncio.sleep(0.2)
    assert not task.done()

    widget.param.trigger("enter_pressed")
    result = await asyncio.wait_for(task, timeout=1)
    assert result == "User provided following clarification: concise answers"
    assert "clarification" not in context


# ---- apply_filter tool (SQLAgent) ----

from lumen.ai.agents.sql import (
    _coerce_filter_value, make_apply_filter_llm_tool, make_apply_filter_tool,
)
from lumen.pipeline import Pipeline


@pytest.fixture
def tiny_filter_pipeline():
    src = DuckDBSource(tables={
        't': "SELECT * FROM (VALUES (1,'A',10.5),(2,'B',20.0),(3,'A',7.5)) AS t(id, cat, val)"
    })
    return Pipeline(source=src, table='t')


def test_coerce_filter_value_ranges_and_passthrough():
    assert _coerce_filter_value({"type": "number"}, [10, 20]) == (10, 20)
    assert _coerce_filter_value({"type": "integer"}, [1, 3]) == (1, 3)
    assert _coerce_filter_value({"type": "number"}, 5) == 5
    assert _coerce_filter_value({"type": "string"}, ["A", "B"]) == ["A", "B"]
    lo, hi = _coerce_filter_value(
        {"type": "string", "format": "datetime"}, ["2020-01-02", "2020-01-05"]
    )
    assert (str(lo), str(hi)) == ("2020-01-02 00:00:00", "2020-01-05 00:00:00")


async def test_apply_filter_tool_unknown_field_is_graceful(tiny_filter_pipeline):
    tool = make_apply_filter_tool(tiny_filter_pipeline)
    msg = await tool.function(field="nope", value=1)
    assert "Cannot filter" in msg
    assert len(tiny_filter_pipeline.data) == 3  # unchanged


async def test_apply_filter_tool_numeric_range(tiny_filter_pipeline):
    tool = make_apply_filter_tool(tiny_filter_pipeline)
    await tool.function(field="val", value=[8, 15])
    assert list(tiny_filter_pipeline.data["val"]) == [10.5]


async def test_apply_filter_tool_replaces_existing_filter(tiny_filter_pipeline):
    tool = make_apply_filter_tool(tiny_filter_pipeline)
    await tool.function(field="cat", value=["A"])
    await tool.function(field="cat", value=["B"])
    assert set(tiny_filter_pipeline.data["cat"]) == {"B"}
    assert len([f for f in tiny_filter_pipeline.filters if f.field == "cat"]) == 1


def test_apply_filter_llm_tool_is_context_gated(tiny_filter_pipeline):
    assert make_apply_filter_llm_tool({}) == []
    assert make_apply_filter_llm_tool({"pipeline": None}) == []
    tool = make_apply_filter_llm_tool({"pipeline": tiny_filter_pipeline})
    assert isinstance(tool, FunctionTool)
    # pipeline is closed over; the LLM only supplies field + value.
    assert set(tool._model.model_fields) == {"field", "value"}


def test_apply_filter_tool_subsets_xarray_like_sel():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")
    import numpy as np

    from lumen.sources.xarray_sql import XArraySQLSource

    ds = xr.Dataset(
        {"temperature": (["lat", "lon"], np.arange(6.0).reshape(3, 2))},
        coords={"lat": ("lat", np.array([10.0, 20.0, 30.0])),
                "lon": ("lon", np.array([100.0, 110.0]))},
    )
    pipeline = Pipeline(source=XArraySQLSource(_dataset=ds), table="temperature")
    tool = make_apply_filter_tool(pipeline)
    asyncio.run(tool.function(field="lat", value=[20.0, 30.0]))
    expected = ds.sel(lat=slice(20.0, 30.0)).to_dataframe().reset_index().shape[0]
    assert len(pipeline.data) == expected
    assert set(pipeline.data["lat"].unique()) == {20.0, 30.0}


async def test_invoke_prompt_forwards_max_retries(llm, monkeypatch):
    """``max_retries`` reaches the LLM instead of the Jinja context.

    ``tools/base.py`` and ``tools/mcp.py`` both pass ``max_retries=3``, but
    ``_invoke_prompt`` had no such parameter, so it fell into ``**prompt_kwargs``
    and was rendered as template context. Those call sites silently ran with the
    single attempt from ``Llm.create_kwargs``.
    """
    from lumen.ai.actor import Actor

    seen = {}

    async def fake_invoke(**kwargs):
        seen.update(kwargs)
        return "ok"

    monkeypatch.setattr(llm, "invoke", fake_invoke)
    actor = Actor(llm=llm)
    await actor._invoke_prompt("main", [{"role": "user", "content": "hi"}], {}, max_retries=3)

    assert seen["max_retries"] == 3


async def test_metadata_lookup_does_not_consume_shared_column_descriptions():
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT 1 as id"})
    tool = MetadataLookup(vector_store=NumpyVectorStore())
    context = {"sources": [source], "provenance_chain": ["global"], "tables_metadata": {}}
    await tool.sync(context)
    slug = f"{source.name}{SOURCE_TABLE_SEPARATOR}orders"
    context["tables_metadata"][slug] = {"columns": {"id": {"description": "Order id", "data_type": "INTEGER"}}}

    messages = [{"role": "user", "content": "Show orders"}]
    for _ in range(2):
        _, outputs = await tool.respond(messages, context)
        (column,) = outputs["metaset"].catalog[slug].columns
        assert column.description == "Order id"
        assert column.metadata == {"data_type": "INTEGER"}
    assert context["tables_metadata"][slug]["columns"]["id"]["description"] == "Order id"
