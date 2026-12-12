"""Helpers that moved out of lumen.ai stay importable from their old homes."""


def test_moved_helpers_are_reexported_from_lumen_ai():
    import lumen.analysis
    import lumen.sources.ingest as ingest

    from lumen.ai.analysis import Analysis
    from lumen.ai.controls.ingest import utils as ingest_utils

    assert Analysis is lumen.analysis.Analysis
    for name in ("FileReadResult", "read_file_to_dataframes", "read_geo_file", "read_html_tables", "read_json_to_dataframe"):
        assert getattr(ingest_utils, name) is getattr(ingest, name)
