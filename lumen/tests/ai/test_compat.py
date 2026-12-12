"""Helpers that moved out of lumen.ai stay importable from their old homes."""


def test_moved_helpers_are_reexported_from_lumen_ai():
    import lumen.analysis
    import lumen.data.vegalite as vegalite
    import lumen.sources.ingest as ingest

    from lumen.ai import config, utils
    from lumen.ai.agents.vega_lite import VegaLiteAgent
    from lumen.ai.analysis import Analysis
    from lumen.ai.controls.ingest import utils as ingest_utils
    from lumen.ai.editors import VegaLiteEditor

    assert Analysis is lumen.analysis.Analysis
    for name in ("_spec_field_references", "is_compound_vegalite", "normalize_vegalite_spec"):
        assert getattr(utils, name) is getattr(vegalite, name)
    assert config.VEGA_MAP_LAYER is vegalite.VEGA_MAP_LAYER
    assert config.VEGA_ZOOMABLE_MAP_ITEMS is vegalite.VEGA_ZOOMABLE_MAP_ITEMS
    for name in ("FileReadResult", "read_file_to_dataframes", "read_geo_file", "read_html_tables", "read_json_to_dataframe"):
        assert getattr(ingest_utils, name) is getattr(ingest, name)
    assert VegaLiteAgent._extract_as_keys([{"aggregate": [{"as": "n"}], "as": "m"}]) == ["m", "n"]
    assert VegaLiteEditor.validate_spec({"mark": "bar"}) == {"mark": "bar"}
