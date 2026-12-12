import enum
import types

from lumen.ai.tools.dbtsl_lookup import _grain_names


def test_dbtsl_lookup_names_the_grains_of_either_dbtsl_release():
    grain = enum.Enum("TimeGranularity", {"MONTH": "MONTH"})
    assert _grain_names(types.SimpleNamespace(queryable_time_granularities=["DAY", "fiscal_quarter"])) == ["DAY", "fiscal_quarter"]
    assert _grain_names(types.SimpleNamespace(queryable_granularities=[grain.MONTH])) == ["MONTH"]
