"""
Take the README and docs landing screenshots in docs/assets/images/.

Serves the US Wind Turbine Database with `lumen serve --flowdash` and a live
model, asks the questions the screenshots show, makes a dashboard from the
answers and captures five surfaces in light and dark at 2x, as WebP. Each
run makes about 20 model requests.

    export OPENROUTER_API_KEY=...
    pixi run -e test-ui python scripts/landing_screenshots.py

Needs `cwebp` on the PATH. Model answers differ between runs, so look at
the shots before committing them.
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

from pathlib import Path

import duckdb

from playwright.sync_api import (
    Page, TimeoutError as PlaywrightTimeout, sync_playwright,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets" / "images"
DATA_URL = "https://datasets.holoviz.org/windturbines/v1/windturbines.parq"

PROJECT = """\
metrics:
  capacity:
    description: Installed wind turbine capacity.
    source: wind_turbines
    table: wind_turbines
    measures:
      capacity_mw: {expr: "SUM(capacity_kw) / 1000.0", format: ",.1f", description: Rated capacity in MW}
      turbines: {expr: "COUNT(*)", description: Number of turbines}
    dimensions:
      state: {column: state, description: Two-letter state code}
      manufacturer: {column: manufacturer}
      year: {column: year, description: Year the turbine went online}
  top_projects:
    description: Projects ranked by installed capacity.
    source: wind_turbines
    sql: SELECT project, state, SUM(capacity_kw) / 1000.0 AS capacity_mw FROM wind_turbines GROUP BY project, state ORDER BY capacity_mw DESC LIMIT :n
    parameters:
      n: {type: integer, default: 10, bounds: [1, 50]}
"""

HERO = "Which states added the most wind capacity since 2010? Show the top 10."
# The dashboard's chat starts with another question, so Recent chats on the home
# page lists two different ones. The projects table leaves out the year, which
# Tabulator formats as "2,021".
DASHBOARD_CHAT = "Which manufacturers built the most turbines since 2010? Top 8 as a bar chart."
FOLLOW_UPS = [
    "Which states added the most wind capacity since 2010? Top 10 as a bar chart.",
    "How many turbines are there in total, and what is their total capacity in GW (capacity_kw is in kW, so divide the sum by 1,000,000)?",
    "List the 10 largest projects by total turbine capacity, with state and number of turbines.",
]
KPIS = (
    "Add two KPI tiles side by side at the top of the dashboard, above the charts: Turbines "
    "(the turbine count) and Capacity (GW), fed from the totals SQL node. Set the caption of the "
    "Turbines tile to 'US total' and the caption of the Capacity tile to 'Installed'. Then hide "
    "the tile that shows the totals SQL table."
)
BROWSER_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]


def prepare(workdir: Path) -> None:
    # Readable column names make readable suggested questions; the per-project
    # capacity column repeats on every turbine row, so it is left out.
    duckdb.sql(f"""
        COPY (SELECT t_state AS state, t_county AS county, p_name AS project, p_year AS year,
          t_manu AS manufacturer, t_model AS model, t_cap AS capacity_kw, t_hh AS hub_height_m,
          t_rd AS rotor_diameter_m, xlong AS longitude, ylat AS latitude
          FROM read_parquet('{DATA_URL}'))
        TO '{workdir / "wind_turbines.csv"}' (HEADER)
    """)
    (workdir / "flowdash.yaml").write_text(PROJECT)


def serve(workdir: Path, port: int, model: str) -> subprocess.Popen:
    lumen = shutil.which("lumen", path=str(Path(sys.executable).parent)) or "lumen"
    proc = subprocess.Popen(
        [lumen, "serve", "wind_turbines.csv", "--flowdash", "--port", str(port), "--agent-model", model],
        cwd=workdir, stdout=subprocess.DEVNULL,
    )
    for _ in range(180):
        if proc.poll() is not None:
            raise RuntimeError(f"lumen serve exited with {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://localhost:{port}/", timeout=2)
            return proc
        except OSError:
            time.sleep(1)
    proc.terminate()
    proc.wait()
    raise RuntimeError("lumen serve did not start")


def ask(page: Page, question: str, placeholder: str, answers: int, timeout: int = 300_000) -> None:
    box = page.get_by_placeholder(placeholder)
    box.fill(question)
    box.press("Enter")
    # The chat's header counts its answers, e.g. "2 answers · today 23:56".
    try:
        page.get_by_text(re.compile(rf"^{answers} answers? ·")).first.wait_for(timeout=timeout)
    except PlaywrightTimeout as exc:
        raise RuntimeError(f"No answer to {question!r} after {timeout // 1000} s") from exc
    page.wait_for_timeout(3000)


def build(base: str, state: Path) -> tuple[str, str]:
    with sync_playwright() as p:
        browser = p.chromium.launch(args=BROWSER_ARGS)
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        page = ctx.new_page()

        page.goto(base)
        ask(page, HERO, "Ask a question about your data", 1)
        hero = page.url

        page.goto(base)
        ask(page, DASHBOARD_CHAT, "Ask a question about your data", 1)
        for n, question in enumerate(FOLLOW_UPS, start=2):
            ask(page, question, "Ask a follow-up", n)
        page.get_by_role("button", name="Make a dashboard").click()
        dialog = page.get_by_role("dialog")
        dialog.get_by_label("Title").fill("US wind turbines")
        dialog.get_by_role("button", name="Make").click()
        dialog.get_by_role("button", name="Open dashboard").click()
        page.wait_for_timeout(8000)
        dashboard = page.url

        page.get_by_role("button", name="Edit").click()
        page.wait_for_timeout(4000)
        page.get_by_role("button", name="Ask about this dashboard", exact=True).filter(visible=True).click()
        box = page.get_by_placeholder("Ask the agent")
        box.wait_for()
        box.fill(KPIS)
        box.press("Enter")
        page.wait_for_timeout(90_000)
        page.get_by_role("button", name="Done").click()
        save = page.get_by_role("button", name="Save and leave")
        save.wait_for(timeout=10_000)
        save.click()
        page.wait_for_timeout(5000)
        page.goto(dashboard)
        try:
            page.locator(".fd-kpi-value").nth(1).wait_for(timeout=60_000)
        except PlaywrightTimeout as exc:
            raise RuntimeError("The assistant did not add the two KPI tiles") from exc
        for _ in range(30):
            values = page.locator(".fd-kpi-value").all_inner_texts()
            if "\u2013" not in values:
                break
            page.wait_for_timeout(1000)
        if not re.fullmatch(r"72,357 ?", values[0]) or not re.match(r"138(\.\d+)? ?GW", values[1]):
            raise RuntimeError(f"The KPI tiles show {values}, not 72,357 and 138 GW")

        ctx.storage_state(path=state)
        browser.close()
    return hero, dashboard


def capture(base: str, hero: str, dashboard: str, state: Path, shots: Path) -> None:
    def explore(page):
        page.goto(hero)
        page.wait_for_timeout(9000)

    def home(page):
        page.goto(base)
        page.wait_for_timeout(7000)

    def board(page):
        page.goto(dashboard)
        page.wait_for_timeout(10000)

    def editor(page):
        board(page)
        page.get_by_role("button", name="Edit").click()
        page.wait_for_timeout(6000)
        # Collapse the inspector and the component list, then fit the graph.
        page.get_by_role("button", name="Hide inspector").first.click()
        page.wait_for_timeout(800)
        page.get_by_role("button", name="Hide components").first.click()
        page.wait_for_timeout(1500)
        page.locator(".react-flow__controls-fitview").first.click()
        page.wait_for_timeout(2000)

    def data(page):
        page.goto(f"{base}/data/metrics")
        page.wait_for_timeout(6000)

    surfaces = {"explore": explore, "home": home, "dashboard": board, "editor": editor, "data": data}
    with sync_playwright() as p:
        browser = p.chromium.launch(args=BROWSER_ARGS)
        for scheme in ("light", "dark"):
            ctx = browser.new_context(
                viewport={"width": 1280, "height": 800}, device_scale_factor=2,
                color_scheme=scheme, storage_state=state,
            )
            for name, go in surfaces.items():
                page = ctx.new_page()
                go(page)
                page.screenshot(path=shots / f"lumen-{name}-{scheme}.png", timeout=120_000)
                page.close()
            ctx.close()
        browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="openrouter:openai/gpt-6-luna=GPT-6 Luna")
    parser.add_argument("--port", type=int, default=5187)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        if not shutil.which("cwebp"):
            raise SystemExit("cwebp is needed to write the WebP files")
        prepare(workdir)
        server = serve(workdir, args.port, args.model)
        try:
            base = f"http://localhost:{args.port}"
            state = workdir / "state.json"
            hero, dashboard = build(base, state)
            shots = workdir / "shots"
            shots.mkdir()
            capture(base, hero, dashboard, state, shots)
        finally:
            server.terminate()
            server.wait()
        args.out.mkdir(parents=True, exist_ok=True)
        for png in sorted(shots.glob("*.png")):
            webp = args.out / f"{png.stem}.webp"
            subprocess.run(["cwebp", "-quiet", "-q", "88", str(png), "-o", str(webp)], check=True)
            sys.stdout.write(f"{webp}\n")


if __name__ == "__main__":
    main()
