import asyncio
import importlib
import json
import multiprocessing
import sqlite3
import subprocess
import sys
import time
import traceback

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from pydantic_evals import Case, Dataset

from lumen.evals.bird import (
    SCORER_STARTUP_GRACE, bird_source, database_path, execute_read_only,
)
from lumen.evals.cases import (
    ARCHITECTURE_CHECKS, OUTCOME_CHECKS, Expected, Inputs,
)
from lumen.evals.pricing import (
    EVAL_PRICING, PRICING_PER_MILLION, Pricing, aggregate, total_usage,
)
from lumen.evals.results import Output, Turn, TurnArtifacts
from lumen.evals.runner import (
    artifacts_path, case_fingerprint, evaluate, run_settings,
)
from lumen.evals.scoring import APPLICABILITY, NOT_APPLICABLE, CheckResult
from lumen.evals.subjects import (
    DEFAULT_SUBJECT, SUBJECTS, Subject, register_subject, resolve_subject,
    subject_spec,
)
from lumen.usage import ToolCall, Usage as Request

from .bird_runner import simulated_bird_case_process
from .cases import (
    BIRD_SAMPLE_IDS, BIRD_STRATIFIED_IDS, DATASET, SUITE_INSTRUCTIONS,
    bird_dataset, source,
)

FIXTURES = (Path(__file__).parent / "fixtures").resolve()


def test_suite_instructions_and_settings_change_the_fingerprint():
    instructions, version = SUITE_INSTRUCTIONS["bird"]
    case = Case(name="test", inputs=Inputs(["Count sales"]))
    baseline = case_fingerprint([case])
    revised = case_fingerprint([case], instructions=instructions, instruction_version=version)
    assert revised != baseline
    assert revised != case_fingerprint([case], instructions=instructions + " More rules", instruction_version=version)
    assert revised != case_fingerprint([case], instructions=instructions, instruction_version=version + "-v2")
    assert case_fingerprint([case], settings={}) == baseline
    assert case_fingerprint([case], settings={"option": 1}) not in (baseline, case_fingerprint([case], settings={"option": 2}))


@pytest.mark.asyncio
async def test_file_join_eval_checks_query_table_choice():
    case = next(case for case in DATASET.cases if case.name == "file_join_refunds")
    sql = ("SELECT o.order_id, r.refund_amount FROM orders_csv o JOIN refunds_json r ON o.order_id = r.order_id "
           "WHERE o.status = 'paid'")
    rows = source(case.inputs).execute(sql).values.tolist()
    turn = Turn(case.inputs.prompts[0], "success", None, [], [], sql, ["order_id", "refund_amount"], rows, len(rows), [])
    dataset = Dataset(name="file_join", cases=[case], evaluators=[CheckResult(scoring="outcome")])
    report = await dataset.evaluate(lambda inputs: Output([turn]))
    assert all(assertion.value for assertion in report.cases[0].assertions.values())

    turn.sql = "SELECT o.order_id, r.refund_amount FROM orders_csv o JOIN other_refunds r ON o.order_id = r.order_id"
    report = await dataset.evaluate(lambda inputs: Output([turn]))
    assert report.cases[0].assertions["sql_contains"].value is False


@pytest.mark.parametrize(("fragment", "table", "sql_matches", "table_matches"), [
    ("SUM", "Sales", True, True),
    ("AVG", "sales", False, True),
    ("sum", "Orders", True, False),
])
@pytest.mark.asyncio
async def test_sql_expectations_ignore_case(fragment, table, sql_matches, table_matches):
    expected = Expected(sql_contains=[fragment], turn_tables=[table])
    case = Case(name="total", inputs=Inputs(["Total sales?"]), metadata=expected)
    dataset = Dataset(name="sales", cases=[case], evaluators=[CheckResult()])
    turn = Turn("Total sales?", "success", "35", [], [], "SELECT SUM(amount) FROM Sales", ["total"], [[35]], 1, [])
    report = await dataset.evaluate(lambda inputs: Output([turn]))
    checks = report.cases[0].assertions
    assert checks["sql_contains"].value is sql_matches
    assert checks["turn_tables"].value is table_matches


def test_bird_stratified_cases_cover_all_databases():
    questions = Path(__file__).parent / "results" / "bird-mini-dev-sqlite.json"
    databases = Path(__file__).parent / "results"
    if not questions.exists() or not databases.exists():
        pytest.skip("BIRD Mini-Dev fixtures not installed")
    ids = tuple(question_id for group in BIRD_STRATIFIED_IDS.values() for question_id in group)
    dataset = bird_dataset(questions, databases, ids)
    assert len(ids) == len(set(ids)) == len(dataset.cases) == 33
    assert len({case.inputs.fixture for case in dataset.cases}) == 11


def test_bird_sample_has_100_distinct_questions_in_three_strata():
    ids = [question_id for group in BIRD_SAMPLE_IDS.values() for question_id in group]
    assert len(ids) == len(set(ids)) == 100
    assert [len(group) for group in BIRD_SAMPLE_IDS.values()] == [34, 33, 33]


def test_local_file_commerce_fixture_uses_read_functions():
    fixture = source(Inputs([], fixture="file_commerce"))
    assert "read_csv(" in fixture.tables["orders_csv"]
    assert "read_json_auto(" in fixture.tables["refunds_json"]
    assert fixture.get("orders_csv").shape[0] == 5
    assert fixture.get("refunds_json").shape[0] == 2


def test_local_read_function_fixture_exposes_expressions():
    fixture = source(Inputs([], fixture="read_functions"))
    assert "READ_CSV(" in fixture.get_sql_expr("orders_csv")
    assert "READ_JSON_AUTO(" in fixture.get_sql_expr("refunds_json")
    assert len(fixture.get("orders_csv")) == 5
    assert len(fixture.get("refunds_json")) == 2


@pytest.mark.parametrize("name", [
    "commerce_select_orders", "file_orders_csv", "file_refunds_json",
    "file_join_paid_orders", "file_join_refunds", "read_csv_function",
    "join_read_functions",
])
def test_local_sql_cases_check_rows_and_tables(name):
    case = next(case for case in DATASET.cases if case.name == name)
    fixture = source(case.inputs)
    expected = case.metadata
    assert expected.rows
    assert sorted(fixture.execute({
        "commerce_select_orders": "SELECT COUNT(*) AS paid_count FROM orders WHERE status = 'paid'",
        "file_orders_csv": "SELECT order_id, amount FROM orders_csv WHERE status = 'paid' ORDER BY order_id",
        "file_refunds_json": "SELECT order_id, refund_amount FROM refunds_json ORDER BY order_id",
        "file_join_paid_orders": "SELECT c.customer, COALESCE(SUM(o.amount), 0) AS paid_total FROM customers c LEFT JOIN orders_csv o ON c.customer_id = o.customer_id AND o.status = 'paid' GROUP BY c.customer ORDER BY c.customer",
        "file_join_refunds": "SELECT o.order_id, r.refund_amount FROM orders_csv o JOIN refunds_json r ON o.order_id = r.order_id WHERE o.status = 'paid' ORDER BY o.order_id",
        "read_csv_function": f"SELECT COUNT(*) AS paid_count FROM read_csv('{FIXTURES / 'orders.csv'}') WHERE status = 'paid'",
        "join_read_functions": f"SELECT o.order_id, r.refund_amount FROM read_csv('{FIXTURES / 'orders.csv'}') o JOIN read_json_auto('{FIXTURES / 'refunds.json'}') r ON o.order_id = r.order_id WHERE o.status = 'paid'",
    }[name]).values.tolist(), key=str) == sorted(expected.rows, key=str)


def test_parallel_bird_runner_checkpoints_in_order_and_times_out(tmp_path, monkeypatch):
    from tests.evals import __main__ as runner

    cases = [Case(name=f"case_{index}", inputs=Inputs([str(index)])) for index in range(1, 4)]
    dataset = Dataset(name="bird_test", cases=cases)
    questions = tmp_path / "questions.json"
    questions.write_text("[]")
    output = tmp_path / "result.json"
    wait, clock = runner.wait, [0.0]
    delivered = []

    def wait_and_expire(receivers, timeout):
        # Once the two other workers have reported, move past the hung one's
        # limit instead of waiting it out.
        # A hung worker sends nothing, so only a bounded wait reaches its limit.
        assert timeout is not None and timeout <= 1
        readable = wait(receivers, timeout=timeout)
        delivered.extend(readable)
        if len(delivered) == 2:
            clock[0] = 3600.0
        return readable

    monkeypatch.setattr(runner, "wait", wait_and_expire)
    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + clock[0]))
    summary = runner.run_all_bird(dataset, output, questions, tmp_path, "test", "openai", "test-key", False, 2,
                                  worker=simulated_bird_case_process, case_timeout=3600)
    saved = json.loads(output.read_text())
    assert [case["name"] for case in saved["cases"]] == [case.name for case in cases]
    assert saved["cases"][1]["assertions"] == {}
    assert "wall-clock limit" in saved["cases"][1]["error"]
    assert summary["completed"] == 3
    assert summary["unscorable"] == 1
    assert runner.run_all_bird(dataset, output, questions, tmp_path, "test", "openai", "test-key", True, 2,
                               worker=simulated_bird_case_process, case_timeout=3600) == summary


def test_parallel_bird_runner_rejects_resume_with_other_settings(tmp_path):
    from tests.evals.__main__ import run_all_bird

    dataset = Dataset(name="bird_test", cases=[Case(name="case_1", inputs=Inputs(["1"]))])
    questions = tmp_path / "questions.json"
    questions.write_text("[]")
    output = tmp_path / "result.json"
    run_all_bird(dataset, output, questions, tmp_path, "test", "openai", "test-key", False, 1,
                 worker=simulated_bird_case_process, case_timeout=60, settings={"option": 1}, subject="fake")
    assert json.loads(output.read_text())["run"]["settings"] == {"option": 1, "subject": "fake", "scoring": "outcome"}
    with pytest.raises(ValueError, match="different case set, settings"):
        run_all_bird(dataset, output, questions, tmp_path, "test", "openai", "test-key", True, 1,
                     worker=simulated_bird_case_process, case_timeout=60, settings={"option": 2}, subject="fake")


def test_parallel_bird_runner_reads_result_sent_before_worker_exit(tmp_path, monkeypatch):
    """A worker that sends and exits while the runner is not waiting still counts."""
    import tests.evals.__main__ as runner

    # Never report readiness, so every result arrives outside wait().
    monkeypatch.setattr(runner, "wait", lambda *args, **kwargs: time.sleep(0.2) or [])
    cases = [Case(name="case_1", inputs=Inputs(["1"]))]
    questions = tmp_path / "questions.json"
    questions.write_text("[]")
    summary = runner.run_all_bird(Dataset(name="bird_test", cases=cases), tmp_path / "result.json", questions,
                                  tmp_path, "test", "openai", "test-key", False, 1,
                                  worker=simulated_bird_case_process, case_timeout=60)
    assert summary["correct"] == 1
    assert summary["unscorable"] == 0


def _nested_bird_score(path, sender):
    try:
        result = (True, execute_read_only(path, "SELECT 1"))
    except Exception:
        result = (False, traceback.format_exc())
    try:
        sender.send(result)
    finally:
        sender.close()


def test_bird_scorer_spawns_inside_case_worker(tmp_path):
    path = tmp_path / "bird.sqlite"
    with closing(sqlite3.connect(path)):
        pass
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    worker = context.Process(target=_nested_bird_score, args=(path, sender))
    worker.start()
    sender.close()
    try:
        # Two nested spawns each re-import lumen, which can take well over 20s
        # on a loaded Windows runner. A crashed worker closes the pipe, so the
        # poll returns early in that case.
        assert receiver.poll(2 * SCORER_STARTUP_GRACE + 30), "Case worker sent no result"
        try:
            ok, result = receiver.recv()
        except EOFError:
            worker.join(timeout=30)
            pytest.fail(f"Case worker exited without a result (exit code {worker.exitcode})")
        assert ok, result
        assert result == {(1,)}
    finally:
        receiver.close()
        worker.join(timeout=30)
        if worker.is_alive():
            worker.terminate()
            worker.join()
    assert worker.exitcode == 0


def test_bird_case_worker_sends_unexpected_errors(monkeypatch):
    from tests.evals import bird_runner

    def fail(args):
        raise RuntimeError("boom")

    monkeypatch.setattr(bird_runner, "run_bird_case", fail)
    receiver, sender = multiprocessing.Pipe(duplex=False)
    bird_runner.run_bird_case_process((1, Case(name="q1", inputs=None)), sender)

    assert receiver.poll(5)
    result = receiver.recv()
    assert result["cases"][0]["name"] == "q1"
    assert result["cases"][0]["error"] == "Worker failed: RuntimeError: boom"
    assert result["cases"][0]["assertions"] == {}
    receiver.close()


@pytest.mark.asyncio
async def test_evaluate_persists_setup_failure_as_case(tmp_path):
    """A failed source setup remains a scored case instead of disappearing from the report."""
    dataset = Dataset[Inputs, Output, Expected](
        name="broken_fixture", cases=[Case(name="broken", inputs=Inputs(["Query missing table"]))],
        evaluators=[CheckResult()],
    )

    def missing_source(inputs):
        raise ValueError("fixture unavailable")

    output = tmp_path / "failed.json"
    report = await evaluate(None, dataset, missing_source, output, subject=FakeSubject())
    saved = json.loads(output.read_text())
    assert not report.failures
    assert saved["cases"][0]["name"] == "broken"
    assert saved["cases"][0]["turns"][0]["status"] == "error"
    assert saved["cases"][0]["assertions"]["status"] is False


def test_commerce_fixture_produces_expected_totals():
    """Joined fixture totals exclude the cancelled order."""
    commerce = source(Inputs([], fixture="commerce"))
    result = commerce.get("orders")
    assert result.loc[result.status == "paid", "amount"].sum() == 105
    assert len(commerce.get("customers")) == 4
    assert set(commerce.get("customers").customer) - set(commerce.get("orders").merge(commerce.get("customers"), on="customer_id").customer) == {"Dee"}


@pytest.mark.asyncio
async def test_evaluator_rejects_wrong_result():
    """A successful task cannot pass when its captured data is wrong."""
    dataset = Dataset[Inputs, Output, Expected](
        name="check_wrong_rows",
        cases=[Case(name="wrong_rows", inputs=Inputs(["total"]), metadata=Expected(rows=[[35]]))],
        evaluators=[CheckResult()],
    )
    report = await dataset.evaluate(lambda inputs: Output([Turn(inputs.prompts[0], "success", None, [], [], None, ["total"], [[34]], 1, [])]))
    assert report.cases[0].assertions["rows"].value is False


@pytest.mark.parametrize(("name", "answer", "matches"), [
    ("sales_followup", "The total is 35.", True),
    ("sales_followup", "The total is **$35.00**.", True),
    ("sales_followup", "The total is 135.", False),
    ("sales_followup", "The total is 350.", False),
    ("sales_followup", "The total is 35.75.", False),
    ("sales_followup", "The total is -35.", False),
    ("sales_followup", "The total is -$35.", False),
    ("sales_followup", "The total is $-35.", False),
    ("sales_followup", "The total is 0.35.", False),
    ("sales_followup", "The total is 35,000.", False),
    ("sales_followup", None, False),
    ("agent_sql_chat", "Category B accounts for 120.", False),
])
@pytest.mark.asyncio
async def test_numeric_answer_contains_in_sales_cases(name, answer, matches):
    """Only a complete value in the final answer satisfies the sales check."""
    case = next(case for case in DATASET.cases if case.name == name)
    dataset = Dataset(name="sales", cases=[case], evaluators=[CheckResult()])
    turns = [Turn(prompt, "success", "35", [], [], None, None, None, None, []) for prompt in case.inputs.prompts]
    turns[-1].answer = answer
    report = await dataset.evaluate(lambda inputs: Output(turns))
    assert report.cases[0].assertions["answer"].value is matches


@pytest.mark.parametrize(("expected", "answer", "matches"), [
    ("35", "135", True),
    ("sale", "sales", True),
    ("sales", "Sales", False),
    (True, "1", False),
    (False, "0", False),
    (35, "30-35", True),
    (35, "30\u221235", True),
    (-35, "30-35", False),
    (35, "35USD", True),
    (35, "35k", False),
    (35, "35%", False),
    (35, "35 %", False),
    (35, "35\u00a0%", False),
    (35, "35\u202f%", False),
    (-1234.5, "Balance: -1,234.50", True),
    (1234.5, "Balance: -1,234.50", False),
    (3, "As of 2024-03-15.", False),
    (15, "As of 2024-03-15.", False),
    (35, "Updated at 10:35.", False),
    (35, "Updated 2024-03-15T10:35:00, total 35.", True),
])
@pytest.mark.asyncio
async def test_answer_contains(expected, answer, matches):
    """Strings are literal substrings and numbers are compared by value."""
    case = Case(name="answer", inputs=Inputs(["total"]), metadata=Expected(answer_contains=expected))
    dataset = Dataset(name="answer", cases=[case], evaluators=[CheckResult()])
    turn = Turn("total", "success", answer, [], [], None, None, None, None, [])
    report = await dataset.evaluate(lambda inputs: Output([turn]))
    assert report.cases[0].assertions["answer"].value is matches


@pytest.mark.parametrize(("arguments", "matches"), [
    ({}, False),
    ({"limit": None}, True),
    ({"limit": None, "offset": 5}, True),
    ({"limit": 10}, False),
])
@pytest.mark.asyncio
async def test_tool_arguments_require_explicit_none(arguments, matches):
    expected = Expected(tool_arguments={"search": {"limit": None}})
    case = Case(name="search", inputs=Inputs(["search"]), metadata=expected)
    dataset = Dataset(name="tools", cases=[case], evaluators=[CheckResult(scoring="all")])
    call = ToolCall("search", arguments, "ok")
    turn = Turn("search", "success", "ok", [], [], None, None, None, None, [], tool_calls=[call])
    report = await dataset.evaluate(lambda inputs: Output([turn]))
    assert report.cases[0].assertions["tool_arguments"].value is matches


@pytest.mark.asyncio
async def test_evaluator_accepts_unordered_rows():
    """SQL results without ORDER BY are compared as row sets."""
    dataset = Dataset[Inputs, Output, Expected](
        name="check_unordered_rows",
        cases=[Case(name="unordered", inputs=Inputs(["by category"]), metadata=Expected(rows=[["A", 15], ["B", 20]]))],
        evaluators=[CheckResult()],
    )
    report = await dataset.evaluate(lambda inputs: Output([Turn(inputs.prompts[0], "success", None, [], [], None, ["category", "total"], [["B", 20], ["A", 15]], 2, [])]))
    assert report.cases[0].assertions["rows"].value is True


@pytest.mark.asyncio
async def test_evaluator_rejects_missing_turn():
    """A multi-turn eval cannot pass after stopping early."""
    dataset = Dataset[Inputs, Output, Expected](
        name="check_missing_turn",
        cases=[Case(name="missing_turn", inputs=Inputs(["first", "second"]))],
        evaluators=[CheckResult()],
    )
    report = await dataset.evaluate(lambda inputs: Output([Turn(inputs.prompts[0], "success", None, [], [], None, None, None, None, [])]))
    assert report.cases[0].assertions["all_turns_completed"].value is False


@pytest.mark.asyncio
async def test_evaluator_rejects_success_without_output():
    """A nominally successful plan must produce something user-visible."""
    dataset = Dataset[Inputs, Output, Expected](
        name="check_missing_output",
        cases=[Case(name="missing_output", inputs=Inputs(["answer"]))],
        evaluators=[CheckResult()],
    )
    report = await dataset.evaluate(lambda inputs: Output([Turn(inputs.prompts[0], "success", None, [], [], None, None, None, None, [])]))
    assert report.cases[0].assertions["output"].value is False


@pytest.mark.asyncio
async def test_evaluator_rejects_task_error_with_rows():
    """Rows do not hide an error recorded by a plan task."""
    dataset = Dataset[Inputs, Output, Expected](
        name="check_task_error",
        cases=[Case(name="task_error", inputs=Inputs(["answer"]), metadata=Expected(rows=[[1]]))],
        evaluators=[CheckResult()],
    )
    turn = Turn("answer", "success", None, ["SQLAgent"], ["success"], "SELECT 1", ["value"], [[1]], 1, [], task_errors=["downstream failed"])
    report = await dataset.evaluate(lambda inputs: Output([turn]))
    assert report.cases[0].assertions["output"].value is False


def test_bird_execution_accuracy_and_read_only_source(tmp_path):
    """Selected BIRD predictions execute on the original SQLite database in read-only mode."""
    db_dir = tmp_path / "dev_databases" / "student_club"
    db_dir.mkdir(parents=True)
    path = db_dir / "student_club.sqlite"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE budget (category TEXT, spent INTEGER)")
        connection.executemany("INSERT INTO budget VALUES (?, ?)", [("Food", 10), ("Food", 20), ("Other", 5)])
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([{
        "question_id": 1380, "db_id": "student_club", "question": "Total spent for food?",
        "evidence": "Food means category = 'Food'", "SQL": "SELECT SUM(spent) FROM budget WHERE category = 'Food'",
        "difficulty": "simple",
    }]))
    dataset = bird_dataset(questions, tmp_path, (1380,))
    assert database_path(tmp_path, "student_club") == path
    assert bird_source(path).get("budget").spent.sum() == 35
    assert execute_read_only(path, "SELECT SUM(spent) FROM budget WHERE category = 'Food'") == {(30,)}
    with pytest.raises(sqlite3.OperationalError):
        execute_read_only(path, "DELETE FROM budget")

    async def evaluate_prediction(sql):
        case = dataset.cases[0]
        turn = Turn(case.inputs.prompts[0], "success", None, ["SQLAgent"], ["success"], sql, ["total"], [[30]], 1, [])
        report = await dataset.evaluate(lambda inputs: Output([turn]))
        return report.cases[0].assertions["execution_accuracy"].value

    assert asyncio.run(evaluate_prediction("SELECT SUM(spent) FROM budget WHERE category = 'Food'"))
    assert not asyncio.run(evaluate_prediction("SELECT SUM(spent) FROM budget"))


def test_bird_gold_failure_is_unscorable(tmp_path):
    """A gold query that cannot run is recorded as an error, not as a model miss."""
    db_dir = tmp_path / "dev_databases" / "student_club"
    db_dir.mkdir(parents=True)
    path = db_dir / "student_club.sqlite"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE budget (spent INTEGER)")
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([{
        "question_id": 1, "db_id": "student_club", "question": "Total spent?", "evidence": "",
        "SQL": "SELECT SUM(missing) FROM budget", "difficulty": "simple",
    }]))
    dataset = bird_dataset(questions, tmp_path, (1,))

    output = tmp_path / "result.json"
    subject = resolve_subject("fake-bird")
    asyncio.run(evaluate(subject.build_model("canned"), dataset, lambda inputs: bird_source(path), output, subject=subject))
    case = json.loads(output.read_text())["cases"][0]

    assert "execution_accuracy" not in case["assertions"]
    assert "Gold SQL failed" in case["error"]

    from tests.evals.dashboard import summarize

    stats = summarize(json.loads(output.read_text()))
    assert (stats["passed"], stats["cases"], stats["unscorable"]) == (0, 0, 1)


def test_dashboard_keeps_partial_run_out_of_complete_group():
    from tests.evals.dashboard import case_table, group_runs

    def report(names, timestamp):
        return {"run": {"dataset": "bird", "model": "m", "commit": "c", "api": "responses", "provider": "openai",
                        "case_fingerprint": "full-suite", "timestamp": timestamp},
                "cases": [{"name": name, "turns": [], "usage": None, "assertions": {"execution_accuracy": True},
                           "duration": 1, "error": None} for name in names],
                "failures": []}

    groups = group_runs({"complete": report(["a", "b"], "2"), "partial": report(["a"], "1")}, "bird")

    assert len(groups) == 2
    assert sorted(case_table(groups)["Case"]) == ["a", "a", "b"]


def test_bird_scorer_times_out_inside_the_child(tmp_path):
    path = tmp_path / "slow.sqlite"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE t (x INTEGER)")
    slow = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n"
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        execute_read_only(path, slow, timeout=1)
    # The child enforces the deadline, so the startup grace is not spent waiting.
    assert time.monotonic() - started < 30


@register_subject("fake")
class FakeSubject:
    """An offline subject: a pydantic-ai agent whose answer becomes the turn's single row."""

    supports_architecture = False
    requires_api_key = False
    sql = "SELECT SUM(amount) AS total FROM sales"

    def __init__(self, surface: str = "v1"):
        self.surface = surface

    def build_model(self, model, *, provider="openai", api_key=None, api=None, instructions=""):
        from pydantic_ai.messages import ModelResponse, TextPart
        from pydantic_ai.models.function import FunctionModel

        return FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart("35")]), model_name=model)

    def fingerprint(self):
        return f"fake-{self.surface}"

    async def run(self, inputs, model, source, documents=None):
        from pydantic_ai import Agent
        from pydantic_ai.messages import ModelMessagesTypeAdapter

        turns, artifacts = [], []
        for prompt in inputs.prompts:
            result = await Agent(model).run(prompt)
            turns.append(Turn(prompt, "success", f"The total is {result.output}.", [], [],
                              self.sql, ["total"], [[int(result.output)]], 1, []))
            artifacts.append(TurnArtifacts(graph="nodes: []\n",
                                           messages=ModelMessagesTypeAdapter.dump_python(result.all_messages(), mode="json")))
        return Output(turns, artifacts=artifacts)


@register_subject("fake-bird")
class FakeBirdSubject(FakeSubject):
    sql = "SELECT SUM(spent) FROM budget WHERE category = 'Food'"


class HangingSubject(FakeSubject):
    async def run(self, inputs, model, source, documents=None):
        await asyncio.sleep(60)


FAKE_DATASET = Dataset[Inputs, Output, Expected](name="fake_subject", cases=[
    Case(name="outcome", inputs=Inputs(["What is the total amount overall?"]),
         metadata=Expected(rows=[[35]], sql_contains=["sum"], answer_contains="35")),
    Case(name="mixed", inputs=Inputs(["What is the total amount overall?"]),
         metadata=Expected(actors=["SQLAgent"], tool_calls=["run_exploration_sql"], rows=[[35]])),
    Case(name="architecture_only", inputs=Inputs(["What is the total amount overall?"]),
         metadata=Expected(actors=["SQLAgent"], planned_actors=["SQLAgent"])),
    Case(name="wrong_rows", inputs=Inputs(["What is the total amount overall?"]),
         metadata=Expected(rows=[[34]])),
], evaluators=[CheckResult()])


def _student_club(tmp_path):
    db_dir = tmp_path / "dev_databases" / "student_club"
    db_dir.mkdir(parents=True)
    path = db_dir / "student_club.sqlite"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE budget (category TEXT, spent INTEGER)")
        connection.executemany("INSERT INTO budget VALUES (?, ?)", [("Food", 10), ("Food", 20), ("Other", 5)])
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([{
        "question_id": 1380, "db_id": "student_club", "question": "Total spent for food?",
        "evidence": "", "SQL": "SELECT SUM(spent) FROM budget WHERE category = 'Food'", "difficulty": "simple",
    }]))
    return questions, bird_dataset(questions, tmp_path, (1380,))


def test_every_expectation_is_tagged():
    from dataclasses import fields

    assert {item.metadata["kind"] for item in fields(Expected)} == {"outcome", "architecture"}
    assert all(item.metadata["check"] for item in fields(Expected))
    assert not ARCHITECTURE_CHECKS & OUTCOME_CHECKS
    assert Expected().expectation_kinds() == set()
    assert Expected(actors=["SQLAgent"], view_type="VegaLiteEditor").expectation_kinds() == {"architecture"}
    assert Expected(actors=["SQLAgent"], rows=[[1]]).expectation_kinds() == {"architecture", "outcome"}
    assert Expected(status="error").expectation_kinds() == {"outcome"}


@pytest.mark.asyncio
async def test_every_emitted_check_is_classified():
    expected = Expected(
        actors=["SQLAgent"], rows=[[1]], view_type="VegaLiteEditor", columns=["x"], answer_contains="a", listing_contains="l",
        chart_mark="bar", chart_fields={"nominal": "x"}, tool_calls=["t"], tool_arguments={"t": {}}, tool_result_contains={"t": []},
        turn_rows=[[[1]]], turn_tables=["t"], sql_contains=["select"], turn_planner_actors=[["SQLAgent"]],
        forbidden_actors=["ChatAgent"], follow_up_types=["new"], planned_actors=["SQLAgent"], document_contains=["d"],
        validation_correct=True, error_contains="e", turn_reads=[None], stable_turns=True,
    )
    dataset = Dataset[Inputs, Output, Expected](name="all", cases=[Case(name="all", inputs=Inputs(["x"]), metadata=expected)],
                                                evaluators=[CheckResult()])
    report = await dataset.evaluate(lambda inputs: Output([Turn("x", "success", "a", [], [], "select", ["x"], [[1]], 1, [], reads=[])]))
    emitted = set(report.cases[0].assertions)
    assert emitted - {"execution_accuracy"} <= ARCHITECTURE_CHECKS | OUTCOME_CHECKS
    assert {item for item in ARCHITECTURE_CHECKS | OUTCOME_CHECKS} - emitted == {"execution_accuracy"}

    class NewCheck(CheckResult):
        def _checks(self, ctx, expected):
            return {"unclassified": True}

    report = await Dataset(name="new", cases=[Case(name="new", inputs=Inputs(["x"]))], evaluators=[NewCheck()]).evaluate(
        lambda inputs: Output([]))
    assert "Unclassified checks: unclassified" in report.cases[0].evaluator_failures[0].error_message


def _turn(rows, reads=None):
    return Turn("q", "success", None, [], [], "select", ["x"], rows, len(rows), [], reads=reads)


@pytest.mark.asyncio
async def test_turn_reads_and_stable_turns():
    expected = Expected(turn_rows=[[[1], [2]], [[3]]], turn_reads=[None, 0], stable_turns=True)
    dataset = Dataset[Inputs, Output, Expected](
        name="follow", cases=[Case(name="follow", inputs=Inputs(["a", "b"]), metadata=expected)], evaluators=[CheckResult()],
    )

    async def scored(output):
        report = await dataset.evaluate(lambda inputs: output)
        return {name: result.value for name, result in report.cases[0].assertions.items()}

    reads_first = Output([_turn([[1], [2]], []), _turn([[3]], [0])])
    assert (await scored(reads_first))["turn_reads"] and (await scored(reads_first))["stable_turns"]
    rebuilt = Output([_turn([[1], [2]], []), _turn([[3]], [])])
    assert not (await scored(rebuilt))["turn_reads"]
    unreported = Output([_turn([[1], [2]]), _turn([[3]])])
    assert "turn_reads" not in await scored(unreported)
    changed = Output([_turn([[1], [2]], []), _turn([[3]], [0])], final_rows=[[[1]], [[3]]])
    assert not (await scored(changed))["stable_turns"]
    joined = Expected(turn_reads=[None, None, [1, 0]])
    turns = [_turn([[1]], []), _turn([[1]], []), _turn([[1]], [0, 1])]
    report = await Dataset(name="j", cases=[Case(name="j", inputs=Inputs(["a", "b", "c"]), metadata=joined)],
                           evaluators=[CheckResult()]).evaluate(lambda inputs: Output(turns))
    assert report.cases[0].assertions["turn_reads"].value is True


def test_unset_follow_up_expectations_leave_case_fingerprints_alone():
    case = Case(name="c", inputs=Inputs(["q"]), metadata=Expected(rows=[[1]]))
    # The fingerprint of this case before turn_reads and stable_turns existed.
    assert case_fingerprint([case]) == "f0a5a514fa24f549a3c2a1767336341bf7543b5d292f313f8984bbea606c7ce7"
    with_follow_ups = Case(name="c", inputs=Inputs(["q"]), metadata=Expected(rows=[[1]], stable_turns=True))
    assert case_fingerprint([with_follow_ups]) != case_fingerprint([case])


@pytest.mark.asyncio
async def test_chart_marks_count_as_output():
    dataset = Dataset[Inputs, Output, Expected](
        name="chart", cases=[Case(name="chart", inputs=Inputs(["Plot"]), metadata=Expected(chart_mark="bar"))],
        evaluators=[CheckResult(scoring="outcome", supports_architecture=False)],
    )
    turn = Turn("Plot", "success", None, [], [], None, None, None, None, [], chart_marks=["bar"])
    report = await dataset.evaluate(lambda inputs: Output([turn]))
    assert all(result.value for result in report.cases[0].assertions.values())
    assert report.cases[0].assertions["output"].value is True


def test_local_cases_not_applicable_under_outcome_scoring():
    not_applicable = {case.name for case in DATASET.cases if case.metadata.expectation_kinds() == {"architecture"}}
    assert not_applicable == {"validation_incomplete"}


def test_subjects_resolve_by_name_and_import_path():
    from lumen.agent.evals import FlowDashSubject

    assert DEFAULT_SUBJECT == "flowdash"
    assert isinstance(resolve_subject(), FlowDashSubject)
    assert isinstance(resolve_subject("flowdash", traces=None), Subject)
    assert isinstance(resolve_subject("fake"), FakeSubject)
    spec = resolve_subject("lumen.agent.evals:FlowDashSubject")
    assert spec.name == "flowdash" and subject_spec(spec) == "lumen.agent.evals:FlowDashSubject"
    # Every subject is named in the settings, as FlowDash always was, so its recorded fingerprints hold.
    assert run_settings(subject=spec.name) == {"subject": "flowdash"}
    assert resolve_subject("tests.evals.test_harness:FakeSubject", surface="v2").fingerprint() == "fake-v2"


def test_resolve_subject_errors():
    with pytest.raises(ValueError, match="Unknown eval subject"):
        resolve_subject("missing")
    with pytest.raises(ModuleNotFoundError):
        resolve_subject("tests.evals.no_such_module:Subject")
    with pytest.raises(TypeError, match="missing: supports_architecture, build_model, fingerprint, run"):
        resolve_subject("tests.evals.test_harness:NotASubject")
    assert "tests.evals.test_harness:NotASubject" not in SUBJECTS
    assert not hasattr(importlib.import_module("tests.evals.test_harness").NotASubject, "name")
    with pytest.raises(TypeError, match="does not support the option\\(s\\) sql_cleanup"):
        resolve_subject("fake", sql_cleanup=False)


def test_unnamed_spec_subject_takes_spec_as_name():
    subject = resolve_subject("tests.evals.test_harness:UnnamedSubject")
    assert subject.name == "tests.evals.test_harness:UnnamedSubject"
    assert SUBJECTS[subject.name] is type(subject)
    assert not hasattr(type(subject), "name")


class NotASubject:
    pass


class UnnamedSubject:
    supports_architecture = False

    def build_model(self, model, **kwargs):
        return model

    def fingerprint(self):
        return None

    async def run(self, inputs, model, source, documents=None):
        return Output([])


def test_subject_fingerprint_is_optional_component():
    case = Case(name="test", inputs=Inputs(["Count sales"]))
    baseline = case_fingerprint([case])
    assert case_fingerprint([case], subject_fingerprint=None) == baseline
    assert case_fingerprint([case], subject_fingerprint="fake-v1") not in (baseline, case_fingerprint([case], subject_fingerprint="fake-v2"))


@pytest.mark.asyncio
async def test_fake_subject_scored_end_to_end_on_outcomes(tmp_path):
    """A subject with a pydantic-ai FunctionModel is scored offline on outcome checks only."""
    subject = resolve_subject("fake")
    model = subject.build_model("canned")
    output = tmp_path / "fake.json"
    report = await evaluate(model, FAKE_DATASET, source, output, subject=subject, scoring="outcome", instructions="Be exact.")
    cases = {case.name: case for case in report.cases}

    assert not report.failures
    assert {name: result.value for name, result in cases["outcome"].assertions.items()} == {
        "all_turns_completed": True, "status": True, "output": True, "rows": True, "answer": True, "sql_contains": True,
    }
    assert set(cases["mixed"].assertions) == {"all_turns_completed", "status", "output", "rows"}
    assert not cases["mixed"].labels
    assert not cases["architecture_only"].assertions
    assert cases["architecture_only"].labels[APPLICABILITY].value == NOT_APPLICABLE
    assert cases["wrong_rows"].assertions["rows"].value is False

    saved = json.loads(output.read_text())
    settings = {"subject": "fake", "scoring": "outcome"}
    assert saved["run"]["subject"] == "fake"
    assert saved["run"]["scoring"] == "outcome"
    assert saved["run"]["settings"] == settings
    assert saved["run"]["model"] == "canned"
    assert saved["run"]["suite_instructions"] == "Be exact."
    assert saved["run"]["subject_fingerprint"] == "fake-v1"
    assert saved["run"]["case_fingerprint"] == case_fingerprint(
        FAKE_DATASET.cases, instructions="Be exact.", settings=settings, subject_fingerprint="fake-v1")
    by_name = {case["name"]: case for case in saved["cases"]}
    assert by_name["architecture_only"]["applicable"] is False
    assert by_name["architecture_only"]["assertions"] == {}
    assert by_name["outcome"]["applicable"] is True
    assert by_name["outcome"]["turns"][0]["rows"] == [[35]]
    assert "artifacts" not in by_name["outcome"]
    sidecar = [json.loads(line) for line in artifacts_path(output).read_text().splitlines()]
    assert [line["name"] for line in sidecar] == [case.name for case in FAKE_DATASET.cases]
    assert sidecar[0]["artifacts"][0]["graph"] == "nodes: []\n"
    assert sidecar[0]["artifacts"][0]["messages"][-1]["parts"][0]["content"] == "35"

    from tests.evals.dashboard import case_table, group_runs, summarize

    stats = summarize(saved)
    assert (stats["passed"], stats["cases"], stats["not_applicable"]) == (2, 3, 1)
    table = case_table(group_runs({"fake": saved}, "fake_subject"))
    assert table.set_index("Case").loc["architecture_only", "Checks"] == "n/a"


@pytest.mark.asyncio
async def test_subject_without_architecture_records_outcome_scoring(tmp_path):
    subject = resolve_subject("fake")
    output = tmp_path / "fake.json"
    report = await evaluate(subject.build_model("canned"), FAKE_DATASET, source, output, subject=subject, scoring="all")
    saved = json.loads(output.read_text())["run"]
    assert (saved["scoring"], saved["settings"]) == ("outcome", {"subject": "fake", "scoring": "outcome"})
    assert set(next(case for case in report.cases if case.name == "mixed").assertions) == {
        "all_turns_completed", "status", "output", "rows"}


@pytest.mark.asyncio
async def test_hanging_subject_records_timeout(tmp_path):
    output = tmp_path / "hang.json"
    report = await evaluate(None, FAKE_DATASET, source, output, "outcome", subject=HangingSubject(), prompt_timeout=0.1)
    saved = json.loads(output.read_text())
    assert saved["cases"][0]["turns"][0]["status"] == "timeout"
    assert report.cases[0].assertions["status"].value is False


@pytest.mark.asyncio
async def test_outcome_scoring_reports_architecture_checks_as_diagnostics():
    """Under outcome scoring a subject that supports architecture checks keeps them as labels."""
    dataset = Dataset[Inputs, Output, Expected](
        name="diagnostics", cases=[
            Case(name="mixed", inputs=Inputs(["Total"]), metadata=Expected(actors=["SQLAgent"], rows=[[35]])),
            Case(name="architecture_only", inputs=Inputs(["Total"]), metadata=Expected(actors=["SQLAgent"])),
        ],
        evaluators=[CheckResult(scoring="outcome")],
    )
    turn = Turn("Total", "success", None, ["ChatAgent"], ["success"], None, ["total"], [[35]], 1, [])
    report = await dataset.evaluate(lambda inputs: Output([turn]))
    cases = {case.name: case for case in report.cases}

    assert set(cases["mixed"].assertions) == {"all_turns_completed", "status", "output", "rows"}
    assert cases["mixed"].labels["diagnostic:actors"].value == "fail"
    assert cases["mixed"].labels["diagnostic:validation"].value == "pass"
    assert not cases["architecture_only"].assertions
    assert cases["architecture_only"].labels[APPLICABILITY].value == NOT_APPLICABLE
    assert cases["architecture_only"].labels["diagnostic:actors"].value == "fail"


@pytest.mark.asyncio
async def test_default_scoring_keeps_architecture_assertions():
    dataset = Dataset[Inputs, Output, Expected](
        name="default", cases=[Case(name="architecture_only", inputs=Inputs(["Total"]), metadata=Expected(actors=["SQLAgent"]))],
        evaluators=[CheckResult()],
    )
    turn = Turn("Total", "success", None, ["SQLAgent"], ["success"], None, ["total"], [[35]], 1, [])
    report = await dataset.evaluate(lambda inputs: Output([turn]))
    case = report.cases[0]
    assert set(case.assertions) == {"all_turns_completed", "status", "output", "validation", "actors"}
    assert not case.labels


def test_dashboard_reads_results_without_subject_fields():
    from tests.evals.dashboard import group_runs, run_table, summarize

    def report(subject=None, scoring=None, applicable=None):
        run = {"dataset": "local", "model": "m", "commit": "c", "api": "responses", "provider": "openai",
               "case_fingerprint": "f", "timestamp": "1"}
        if subject:
            run.update(subject=subject, scoring=scoring)
        case = {"name": "a", "turns": [], "usage": None, "assertions": {"rows": True}, "duration": 1, "error": None}
        if applicable is not None:
            case |= {"applicable": applicable, "diagnostics": {}}
        return {"run": run, "cases": [case], "failures": []}

    old, new = report(), report("lumen", "all", True)
    assert summarize(old) == summarize(new)
    assert len(group_runs({"old": old, "new": new}, "local")) == 1
    groups = group_runs({"old": old, "fake": report("fake", "outcome", False)}, "local")
    assert len(groups) == 2
    table = run_table(groups).set_index("Run")
    assert table.loc["fake", "Subject"] == "fake"
    assert (table.loc["fake", "Cases"], table.loc["fake", "N/A"]) == (0, 1)
    assert (table.loc["old", "Subject"], table.loc["old", "Scoring"]) == ("lumen", "all")


def test_parallel_bird_runner_records_subject_and_scoring(tmp_path):
    from tests.evals.__main__ import run_all_bird

    dataset = Dataset(name="bird_test", cases=[Case(name="case_1", inputs=Inputs(["1"]))])
    questions = tmp_path / "questions.json"
    questions.write_text("[]")
    default, fake = tmp_path / "default.json", tmp_path / "fake.json"
    for output, settings in ((default, None), (fake, {"subject": "fake"})):
        run_all_bird(dataset, output, questions, tmp_path, "test", "openai", "test-key", False, 1,
                     worker=simulated_bird_case_process, case_timeout=60, settings=settings)
    default, fake = json.loads(default.read_text())["run"], json.loads(fake.read_text())["run"]
    from lumen.agent.evals import agent_fingerprint

    assert (default["subject"], default["scoring"], default["subject_fingerprint"]) == ("flowdash", "outcome", agent_fingerprint())
    assert (fake["subject"], fake["scoring"], fake["subject_fingerprint"]) == ("fake", "outcome", "fake-v1")
    assert fake["settings"] == {"subject": "fake", "scoring": "outcome"}
    assert default["case_fingerprint"] != fake["case_fingerprint"]


def test_bird_worker_resolves_subject_by_spec(tmp_path):
    from tests.evals.bird_runner import run_bird_case

    _, dataset = _student_club(tmp_path)
    subject = resolve_subject("fake-bird")
    settings = run_settings(subject=subject.name, scoring="outcome")
    args = (1, dataset.cases[0], tmp_path, "canned", "openai", None, tmp_path / "bird.json", "Exact rows.", "v1",
            settings, None, subject_spec(subject))
    result = run_bird_case(args)
    case = result["cases"][0]
    assert result["run"]["subject"] == "fake-bird"
    assert result["run"]["model"] == "canned"
    assert result["run"]["suite_instructions"] == "Exact rows."
    assert result["run"]["settings"] == {"subject": "fake-bird", "scoring": "outcome"}
    assert case["assertions"] == {"all_turns_completed": True, "status": True, "output": True, "execution_accuracy": True}
    assert result["artifacts"][0]["name"] == case["name"]
    assert not list(tmp_path.glob("bird.1.current*"))


def _run_cli(monkeypatch, *argv):
    from tests.evals.__main__ import main

    monkeypatch.setattr("sys.argv", ["tests.evals", *argv])
    with pytest.raises(SystemExit) as exc:
        main()
    return exc.value.code


def test_cli_rejects_invalid_subject_options(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert _run_cli(monkeypatch, "--subject", "missing") == 2
    assert "Unknown eval subject 'missing'" in capsys.readouterr().err
    assert _run_cli(monkeypatch, "--case", "sales_total") == 2
    assert "API key is required" in capsys.readouterr().err


def test_cli_runs_offline_subject_without_key(monkeypatch, tmp_path):
    from tests.evals.__main__ import main

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    output = tmp_path / "cli.json"
    monkeypatch.setattr("sys.argv", ["tests.evals", "--subject", "fake", "--case", "sales_total", "--output", str(output)])
    main()
    saved = json.loads(output.read_text())
    assert (saved["run"]["subject"], saved["run"]["scoring"]) == ("fake", "outcome")
    assert saved["cases"][0]["assertions"]["rows"] is True
    assert "actors" not in saved["cases"][0]["assertions"]



def test_cli_runs_the_ollama_provider_only_for_the_flowdash_subject(monkeypatch, capsys):
    import tests.evals.__main__ as runner

    class Built(Exception):
        pass

    built = []

    class Subject:
        name = "flowdash"
        supports_architecture = False

        def build_model(self, model, **kwargs):
            built.append((model, kwargs))
            raise Built

    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert _run_cli(monkeypatch, "--subject", "fake", "--provider", "ollama") == 2
    assert "--provider ollama needs --subject flowdash" in capsys.readouterr().err

    monkeypatch.setattr(runner, "resolve_subject", lambda spec, **kwargs: Subject())
    monkeypatch.setattr("sys.argv", ["tests.evals", "--subject", "flowdash", "--provider", "ollama",
                                     "--model", "gpt-oss:20b"])
    with pytest.raises(Built):
        runner.main()
    assert built[0][0] == "gpt-oss:20b"
    assert (built[0][1]["provider"], built[0][1]["api_key"]) == ("ollama", None)

DOCUMENT_CASES = [case.name for case in DATASET.cases if case.inputs.fixture == "documents"]


@pytest.fixture
def live_ollama(monkeypatch):
    """The real FlowDash subject on a live Ollama model that may not send a request."""
    import pydantic_ai.models

    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "LUMEN_AGENT_TRACES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(pydantic_ai.models, "ALLOW_MODEL_REQUESTS", False)


def test_cli_rejects_a_document_case_on_a_live_flowdash_model(live_ollama, monkeypatch, capsys, tmp_path):
    assert DOCUMENT_CASES == ["document_list", "document_summary"]
    for name in DOCUMENT_CASES:
        output = tmp_path / f"{name}.json"
        assert _run_cli(monkeypatch, "--provider", "ollama", "--case", name, "--output", str(output)) == 2
        error = capsys.readouterr().err
        assert f"{name} is a document case" in error and "pytest tests/evals/test_documents.py" in error
        assert not output.exists()


def test_cli_leaves_document_cases_out_of_a_live_flowdash_run(live_ollama, monkeypatch, caplog, tmp_path):
    from lumen.agent.evals import agent_fingerprint

    output = tmp_path / "live.json"
    assert _run_cli(monkeypatch, "--provider", "ollama", "--model", "gpt-oss:20b", "--output", str(output)) == 1
    saved = json.loads(output.read_text())
    cases = [case for case in DATASET.cases if case.name not in DOCUMENT_CASES]
    assert [case["name"] for case in saved["cases"]] == [case.name for case in cases]
    # Every case failed only because the model may not be called.
    assert all("ALLOW_MODEL_REQUESTS" in str(case["turns"]) for case in saved["cases"])
    fixtures = {case.inputs.fixture: source(case.inputs).tables for case in cases}
    assert "documents" not in fixtures
    assert saved["run"]["case_fingerprint"] == case_fingerprint(cases, fixtures, settings=saved["run"]["settings"],
                                                                subject_fingerprint=agent_fingerprint())
    assert "Skipping the document cases document_list, document_summary" in caplog.text


def test_bird_runner_resolves_the_subject_in_a_spawned_worker(tmp_path):
    from tests.evals.__main__ import run_all_bird

    questions, dataset = _student_club(tmp_path)
    output = tmp_path / "spawned.json"
    summary = run_all_bird(dataset, output, questions, tmp_path, "canned", "openai", None, False, 1,
                           case_timeout=240, settings=run_settings(subject="fake-bird", scoring="outcome"),
                           subject="fake-bird")
    assert summary == {"completed": 1, "total": 1, "correct": 1, "unscorable": 0, "failed": 0}
    saved = json.loads(output.read_text())
    assert saved["run"]["subject"] == "fake-bird"
    assert saved["cases"][0]["assertions"]["execution_accuracy"] is True
    (line,) = artifacts_path(output).read_text().splitlines()
    assert json.loads(line)["name"] == saved["cases"][0]["name"]


CLI_HELP = "import runpy; sys.argv = ['tests.evals', '--help']; runpy.run_module('tests.evals', run_name='__main__')"


@pytest.mark.parametrize(("hidden", "code", "expected"), [
    (["sqlalchemy"], "import tests.evals.__main__, lumen.evals.bird", ""),
    (["sqlalchemy"], CLI_HELP, ""),
    (["sqlalchemy"], "from lumen.evals.bird import bird_source; bird_source(__import__('pathlib').Path('x'))", "pip install lumen[sql]"),
    (["pydantic_evals"], "import lumen.evals.bird", 'pip install "lumen[evals]"'),
    (["sqlalchemy", "pydantic_evals"], "import lumen.evals.bird", 'pip install "lumen[evals]"'),
    (["pydantic_evals"], CLI_HELP, 'pip install "lumen[evals]"'),
    (["sqlalchemy", "pydantic_evals"], CLI_HELP, 'pip install "lumen[evals]"'),
])
def test_optional_eval_dependencies_fail_with_install_hints(hidden, code, expected):
    blocked = "; ".join(f"sys.modules[{name!r}] = None" for name in hidden)
    result = subprocess.run([sys.executable, "-c", f"import sys; {blocked}; {code}"], capture_output=True, text=True,
                            check=False, cwd=Path(__file__).parents[2])
    assert (result.returncode == 0) == (not expected), result.stderr
    assert expected in result.stderr


@pytest.mark.parametrize(("error", "message"), [
    (TimeoutError(), "Case exceeded the 240s evaluation limit"),
    (OSError("disk full"), "Harness failed: OSError: disk full"),
])
def test_bird_case_labels_harness_errors(tmp_path, monkeypatch, error, message):
    from tests.evals import bird_runner

    async def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(bird_runner, "evaluate", fail)
    case = Case(name="q1", inputs=None)
    result = bird_runner.run_bird_case((1, case, tmp_path, "m", "openai", "test-key", tmp_path / "out.json",
                                        "", "", {}, None, "fake"))

    assert result["cases"][0]["error"] == message
    assert result["cases"][0]["assertions"] == {}


@pytest.mark.parametrize("module", ["lumen.evals.scoring", "lumen.evals.runner", "lumen.evals.bird"])
def test_scoring_and_running_without_the_extra_name_it(monkeypatch, module):
    import sys

    monkeypatch.setitem(sys.modules, "pydantic_evals", None)
    monkeypatch.setitem(sys.modules, "pydantic_evals.evaluators", None)
    for name in ("lumen.evals.scoring", "lumen.evals.runner", "lumen.evals.bird"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    with pytest.raises(ImportError, match=r"pip install \"lumen\[evals\]\""):
        importlib.import_module(module)


def test_the_eval_contracts_and_the_flowdash_subject_need_neither_the_extra_nor_lumen_ai():
    code = (
        "import sys; sys.modules['pydantic_evals'] = None; "
        "import lumen.evals.cases, lumen.evals.results, lumen.evals.pricing, lumen.evals.subjects, lumen.agent.evals; "
        "print(sorted(m for m in sys.modules if m == 'lumen.ai' or m.startswith('lumen.ai.')))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def _request(model="gpt-6-luna", input_tokens=1000, output_tokens=10, cached=0, written=0, cost=None):
    return Request(model, input_tokens, output_tokens, cached, cost, written)


def test_aggregate_counts_requests_and_prices_the_first_uncached_when_cold():
    requests = [_request(cached=800), _request(input_tokens=2000, output_tokens=20, cached=1500)]
    warm, cold = aggregate(requests), aggregate(requests, first=True)

    assert (warm.requests, warm.input_tokens, warm.output_tokens, warm.cached_tokens) == (2, 3000, 30, 2300)
    assert warm.cost_usd == pytest.approx(((200 + 500) * 0.10 + 2300 * 0.01 + 30 * 0.50) / 1_000_000)
    assert warm.cold_cost_usd == pytest.approx(warm.cost_usd)
    assert cold.cold_cost_usd == pytest.approx(cold.cost_usd + 800 * (0.10 - 0.01) / 1_000_000)
    total = total_usage([cold, warm])
    assert total.requests == 4 and total.cold_cost_usd == pytest.approx(cold.cold_cost_usd + warm.cost_usd)
    assert aggregate([]) is None and total_usage([None]) is None


def test_aggregate_prices_cache_writes_where_the_provider_charges_them():
    written = aggregate([_request("anthropic/claude-haiku-5.5", 1000, 0, 0, 1000)], first=True)
    assert written.cache_write_tokens == 1000
    assert written.cost_usd == pytest.approx(1000 * 0.125 / 1_000_000)
    cached = _request("anthropic/claude-haiku-5.5", 1000, 0, 1000)
    assert EVAL_PRICING.cold_surcharge(cached) == pytest.approx(1000 * (0.125 - 0.01) / 1_000_000)
    # Without a cache write rate the write is priced as input and a cold start costs the input rate.
    assert EVAL_PRICING.cost(_request(cached=0, written=1000)) == pytest.approx(EVAL_PRICING.cost(_request()))
    assert EVAL_PRICING.cold_surcharge(_request(cached=1000)) == pytest.approx(1000 * (0.10 - 0.01) / 1_000_000)


def test_sonnet_56_prices_cache_reads_and_writes_separately():
    request = _request("anthropic/claude-sonnet-5.6", cached=600, written=100)
    expected = (300 * 2 + 600 * 0.10 + 100 * 2.50 + 10 * 10) / 1_000_000
    assert EVAL_PRICING.cost(request) == pytest.approx(expected)


def test_unknown_models_leave_the_cost_unknown_not_zero():
    unknown = _request("unknown-model", cost=0.5)
    assert EVAL_PRICING.cost(unknown) is None and EVAL_PRICING.cold_surcharge(unknown) is None
    usage = aggregate([_request(), unknown], first=True)
    assert (usage.requests, usage.input_tokens) == (2, 2000)
    assert usage.cost_usd is None and usage.cold_cost_usd is None
    assert total_usage([aggregate([_request()]), usage]).cost_usd is None
    custom = aggregate([unknown], pricing=Pricing({"unknown-model": {"input": 1.0, "output": 2.0}}))
    assert custom.cost_usd == pytest.approx((1000 * 1.0 + 10 * 2.0) / 1_000_000)


def test_the_pricing_policy_ignores_the_providers_cost_and_matches_dated_snapshots():
    assert EVAL_PRICING.rates is PRICING_PER_MILLION
    priced = aggregate([_request(cost=99.0)])
    assert priced.cost_usd == pytest.approx((1000 * 0.10 + 10 * 0.50) / 1_000_000)
    snapshot = aggregate([_request("gpt-4.1-nano-2025-04-14")])
    assert snapshot.cost_usd == pytest.approx(aggregate([_request("gpt-4.1-nano")]).cost_usd)
