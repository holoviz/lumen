import subprocess
import sys

from unittest.mock import patch

import pytest

IPython = pytest.importorskip("IPython")

import pandas as pd

from IPython.core.error import UsageError
from IPython.core.interactiveshell import InteractiveShell
from pydantic_ai.models.test import TestModel as OfflineModel

from lumen.notebook import configure, load_ipython_extension, read


@pytest.fixture
def shell():
    shell = InteractiveShell.instance()
    load_ipython_extension(shell)
    shell.user_ns.update(penguins="the source", year=2008)
    yield shell
    for name in ("penguins", "year", "_lumen", "heaviest"):
        shell.user_ns.pop(name, None)


def test_cell_magic_asks_the_cell_with_variables_filled_in(shell):
    with patch("lumen.notebook.magic.ask", return_value="answer") as ask:
        result = shell.run_cell_magic("lumen", "penguins --as heaviest", "Which species was heaviest in {year}?\n")
    ask.assert_called_once_with("the source", "Which species was heaviest in 2008?")
    assert result == "answer" and shell.user_ns["heaviest"] == "answer"


def test_line_magic_asks_the_rest_of_the_line(shell):
    shell.user_ns["penguins"] = read(pd.DataFrame({"year": [2008]}))
    previous = configure()["llm"]
    try:
        configure(llm=OfflineModel(call_tools=[], custom_output_text="One."))
        shell.run_cell("%lumen penguins How many penguins in {year}?")
    finally:
        configure(llm=previous)
    assert shell.user_ns["_lumen"].value == "One."
    assert shell.user_ns["_lumen"].question == "How many penguins in 2008?"


@pytest.mark.parametrize("line, cell, message", [
    ("penguins --confirm", "Rows?", "--confirm is no longer supported"),
    ("nothing", "Rows?", "No variable named 'nothing'"),
    ("penguins", "Rows in {month}?", "names {month}"),
    ("penguins", "   ", "Write the question"),
    ("penguins heaviest", "Rows?", "put the question in the cell"),
    ("penguins --as --confirm", "Rows?", "--as needs a variable name"),
])
def test_magic_errors_say_what_to_fix(shell, line, cell, message):
    with patch("lumen.notebook.magic.ask") as ask, pytest.raises(UsageError, match=message):
        shell.run_cell_magic("lumen", line, cell)
    ask.assert_not_called()


def test_importing_lumen_notebook_does_not_load_the_magics():
    code = "import sys, lumen.notebook; assert 'lumen.notebook.magic' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_quote_in_the_question_is_kept(shell):
    with patch("lumen.notebook.magic.ask", return_value="answer") as ask:
        shell.run_cell_magic("lumen", "penguins", "What's the \"max\" mass?\n")
        shell.run_cell("%lumen penguins What's the max")
    assert [call.args[1] for call in ask.call_args_list] == ['What\'s the "max" mass?', "What's the max"]


@pytest.mark.parametrize("cell", ["Rows {", "Row {0}", "Row {year.nope}"])
def test_a_stray_brace_is_a_usage_error(shell, cell):
    with pytest.raises(UsageError, match=r"brace|variable"):
        shell.run_cell_magic("lumen", "penguins", cell)


@pytest.mark.parametrize("cell", [
    "Rows in {year.__class__}?", "Rows in {year.__class__.__init__.__globals__}?",
    "Rows in {penguins[0]}?", "Rows in {year!r}?", "Rows in {year:>10}?", "Rows in {}?",
])
def test_only_plain_variable_names_are_filled_in(shell, cell):
    with patch("lumen.notebook.magic.ask") as ask, pytest.raises(UsageError, match="brace that is not a variable"):
        shell.run_cell_magic("lumen", "penguins", cell)
    ask.assert_not_called()


def test_literal_braces_and_repeated_variables(shell):
    with patch("lumen.notebook.magic.ask", return_value="answer") as ask:
        shell.run_cell_magic("lumen", "penguins", "{{year}} {year}, {year}: {{}}")
    ask.assert_called_once_with("the source", "{year} 2008, 2008: {}")
