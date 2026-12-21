"""Helpers that moved out of lumen.ai stay importable from their old homes."""


def test_moved_helpers_are_reexported_from_lumen_ai():
    import lumen.analysis

    from lumen.ai.analysis import Analysis

    assert Analysis is lumen.analysis.Analysis
