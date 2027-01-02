"""
Playwright UI test for placing a FlowDash row map (Embed and project + Cartesian
DatashaderLayer DeckGL view) from Lumen's Explore agent using a scripted model.
"""
from __future__ import annotations

import json
import os
import re

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")

from panel.tests.util import serve_component
from PIL import Image
from playwright.sync_api import expect
from pydantic_ai.messages import (
    ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart,
)
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

import lumen.agent as lumen_agent

from lumen.flowdash.app import build_routes

pytestmark = [
    pytest.mark.ui,
    pytest.mark.filterwarnings("ignore:reference already known"),
]

QUESTION = "Show the structure, clusters and outliers of the penguins table."
SQL = (
    "SELECT penguin_id, species, island, bill_length_mm, bill_depth_mm, "
    "flipper_length_mm, body_mass_g FROM penguins"
)
COLS = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]

SCRIPT = [
    ToolCallPart("list_tables", {}),
    ToolCallPart("add_sql", {"source": "local", "name": "penguin_rows", "sql": SQL}),
    ToolCallPart("load_tools", {"bundle": "maps"}),
    ToolCallPart(
        "add_row_map",
        {
            "data": "penguin_rows",
            "name": "penguin_row_map",
            "columns": COLS,
            "category": "species",
            "row_key": "penguin_id",
            "method": "pca",
        },
    ),
    TextPart(
        "Here is an exploratory row map of the penguins table using bill_length_mm, "
        "bill_depth_mm, flipper_length_mm and body_mass_g, coloured by species (with "
        "penguin_id as the row key). Treat the map as exploratory: distances and cluster "
        "sizes are not meaningful."
    ),
]


def _respond(messages, info):
    start = max(
        i for i, message in enumerate(messages) if isinstance(message, ModelRequest)
        for part in message.parts if isinstance(part, UserPromptPart)
        if QUESTION in str(part.content)
    )
    step = sum(isinstance(message, ModelResponse) for message in messages[start:])
    return ModelResponse(parts=[SCRIPT[min(step, len(SCRIPT) - 1)]])


async def _stream(messages, info):
    for i, part in enumerate(_respond(messages, info).parts):
        if isinstance(part, TextPart):
            yield part.content
        else:
            yield {i: DeltaToolCall(name=part.tool_name, json_args=json.dumps(part.args))}


def _write_penguins_csv(path: Path) -> None:
    rng = np.random.default_rng(42)
    specs = [
        ("Adelie", "Torgersen", 38.8, 18.3, 190.0, 3700.0, 140),
        ("Gentoo", "Biscoe", 47.5, 15.0, 217.0, 5080.0, 130),
        ("Chinstrap", "Dream", 48.8, 18.4, 196.0, 3730.0, 90),
    ]
    rows = []
    row_id = 1
    for species, island, bl, bd, fl, bm, count in specs:
        for _ in range(count):
            rows.append({
                "penguin_id": row_id,
                "species": species,
                "island": island,
                "bill_length_mm": round(float(bl + rng.normal(0, 2.4)), 2),
                "bill_depth_mm": round(float(bd + rng.normal(0, 1.1)), 2),
                "flipper_length_mm": round(float(fl + rng.normal(0, 6.2)), 1),
                "body_mass_g": round(float(bm + rng.normal(0, 360.0)), 1),
            })
            row_id += 1
    # A few distinct outliers so they stand out visually on the projection.
    for species, island, bl, bd, fl, bm in [
        ("Adelie", "Torgersen", 32.0, 22.8, 168.0, 2650.0),
        ("Gentoo", "Biscoe", 59.5, 12.6, 236.0, 6450.0),
        ("Chinstrap", "Dream", 58.2, 21.4, 212.0, 4900.0),
    ]:
        rows.append({
            "penguin_id": row_id,
            "species": species,
            "island": island,
            "bill_length_mm": bl,
            "bill_depth_mm": bd,
            "flipper_length_mm": fl,
            "body_mass_g": bm,
        })
        row_id += 1
    pd.DataFrame(rows).to_csv(path, index=False)


def _has_points_runtime() -> bool:
    if not os.environ.get("FLOWDASH_DATASHADER_BUNDLE"):
        return False
    try:
        import datashader_rs  # noqa: F401
        import panel_deckgl  # noqa: F401
    except ImportError:
        return False
    return True


def test_explore_renders_row_map_answer(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_penguins_csv(tmp_path / "penguins.csv")

    model = FunctionModel(_respond, stream_function=_stream, model_name="scripted")
    create, explore = lumen_agent.create_agent, lumen_agent.create_explore_agent
    monkeypatch.setattr(lumen_agent, "create_agent", lambda _model=None, **kw: create(model, **kw))
    monkeypatch.setattr(lumen_agent, "create_explore_agent", lambda _model=None, **kw: explore(model, **kw))

    routes = build_routes(["penguins.csv"], db_path=tmp_path / "dash.db", agent_model="test")
    page.set_viewport_size({"width": 1400, "height": 950})
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    serve_component(page, routes, subpaths=True)

    composer = page.locator(".flowdash-home-ask textarea").first
    expect(composer).to_be_visible(timeout=20000)
    composer.fill(QUESTION)
    composer.press("Enter")

    card = page.locator(".pa-answer-card").first
    expect(card).to_be_visible(timeout=30000)
    expect(page.get_by_text("bill_length_mm", exact=False).first).to_be_visible(timeout=30000)
    expect(page.get_by_text("exploratory", exact=False).first).to_be_visible(timeout=30000)

    summary = page.get_by_role("button", name=re.compile("mapped rows", re.IGNORECASE)).first
    expect(summary).to_be_visible(timeout=30000)
    summary.click()
    steps = page.get_by_role("list", name=re.compile("mapped rows", re.IGNORECASE)).first
    expect(steps.get_by_text("Mapped rows", exact=True)).to_be_visible()

    if _has_points_runtime():
        expect(card.get_by_text("Exploratory (PCA)", exact=False)).to_be_visible(timeout=30000)
        expect(card.get_by_text("Adelie", exact=True)).to_be_visible(timeout=15000)
        expect(card.get_by_text("Gentoo", exact=True)).to_be_visible(timeout=15000)
        expect(card.get_by_text("Chinstrap", exact=True)).to_be_visible(timeout=15000)
        canvas = card.locator("canvas[data-selection-tool]").first
        expect(canvas).to_be_visible(timeout=15000)
        # Wait until the WebGL canvas draws non-uniform pixels (points rendered).
        def drawn() -> bool:
            rgb = np.asarray(Image.open(BytesIO(canvas.screenshot())).convert("RGB"))
            return int(np.ptp(rgb, axis=2).sum()) > 0

        for _ in range(40):
            if drawn():
                break
            page.wait_for_timeout(250)
        assert drawn(), "DatashaderLayer canvas stayed blank"
    else:
        expect(card.get_by_text("panel-flowdash[points]", exact=False)).to_be_visible(timeout=30000)

    if screenshot_path := os.environ.get("LUMEN_DX55_SCREENSHOT"):
        Path(screenshot_path).parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=screenshot_path, full_page=False)

    assert not errors
