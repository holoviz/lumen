import pytest

from pydantic_evals import Case, Dataset

from lumen.evals.cases import Expected, Inputs
from lumen.evals.results import Output, Turn
from lumen.evals.scoring import CheckResult


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rows, expected, matches",
    [
        ([[1.5], [1.0]], [[1], [1.5]], True),
        ([[1.0], [1.5], [1.0]], [[1], [1], [1.5]], True),
        ([[1], [1.5], [1.5]], [[1], [1], [1.5]], False),
        ([[{"b": 1, "a": 2}], [None]], [[None], [{"a": 2, "b": 1}]], True),
        (None, [], False),
    ],
)
async def test_unordered_row_checks(rows, expected, matches):
    """Compare values across all row checks, retaining duplicate counts."""
    metadata = Expected(rows=expected, turn_rows=[expected], stable_turns=True)
    dataset = Dataset[Inputs, Output, Expected](
        name="check_row_values",
        cases=[Case(name="values", inputs=Inputs(["show values"]), metadata=metadata)],
        evaluators=[CheckResult()],
    )
    turn = Turn("show values", "success", None, [], [], None, ["value"], rows, len(rows or []), [])
    report = await dataset.evaluate(lambda inputs: Output([turn]))
    for check in ("rows", "turn_rows", "stable_turns"):
        assert report.cases[0].assertions[check].value is matches
