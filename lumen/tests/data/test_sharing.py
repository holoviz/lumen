import pandas as pd
import pytest

from lumen.data.sharing import MASK, looks_like_pii, sharing
from lumen.data.stats import (
    EXACT, ColumnStats, TableStats, render_column,
)

SECRET_CITY = "Zanzibar"


@pytest.fixture(autouse=True)
def default_sharing():
    yield
    sharing.param.update(share="sample", mask_pii=False)


@pytest.mark.parametrize("column, values, expected", [
    ("customer_email", (), True),
    ("BillingAddress", (), True),
    ("date_of_birth", (), True),
    ("contact", ["a@b.com", "c@d.org", "x"], True),
    ("species", (), False),
    ("product_name", (), False),
    ("birth_rate", (), False),
    ("note", ["hello", "world"], False),
])
def test_looks_like_pii(column, values, expected):
    assert looks_like_pii(column, values) is expected


def test_table_stats_lines_follow_the_sharing_level():
    stats = TableStats(table="t", method=EXACT, rows=12, rows_exact=True)
    city = ColumnStats(name="city", type="VARCHAR", kind="string", nulls=0.0, distinct=3,
                       values=[[SECRET_CITY, 4], ["Oslo", 4], ["Lima", 4]], values_complete=True)
    email = ColumnStats(name="email", type="VARCHAR", kind="string", nulls=0.0, distinct=3,
                        examples=["ann@example.com"])
    assert SECRET_CITY in render_column(city, stats)
    sharing.mask_pii = True
    assert "ann@example.com" not in render_column(email, stats)
    assert SECRET_CITY in render_column(city, stats)
    sharing.share = "schema"
    assert render_column(city, stats) == "city VARCHAR 3 distinct"
    sharing.share = "none"
    assert render_column(city, stats) == "city"


def test_mask_frame_masks_string_dtype_columns():
    from lumen.data.sharing import mask_frame

    sharing.mask_pii = True
    df = pd.DataFrame({"contact": pd.Series(["a@b.com", "c@d.org"], dtype="string"), "n": [1, 2]})
    masked = mask_frame(df)
    assert masked["contact"].tolist() == [MASK, MASK] and masked["n"].tolist() == [1, 2]


@pytest.mark.parametrize("env, expected", [("Schema", "schema"), (" NONE ", "none"), ("", "sample")])
def test_share_env_is_normalised(monkeypatch, env, expected):
    from lumen.data.sharing import _env_share

    monkeypatch.setenv("LUMEN_AI_SHARE", env)
    assert _env_share() == expected


def test_bad_share_env_warns_and_shares_nothing(monkeypatch):
    from lumen.data.sharing import _env_share

    monkeypatch.setenv("LUMEN_AI_SHARE", "names")
    with pytest.warns(UserWarning, match="LUMEN_AI_SHARE"):
        assert _env_share() == "none"


@pytest.mark.parametrize("env, expected", [("yes", True), ("ON", True), ("1", True), ("no", False), ("", False)])
def test_mask_pii_env_accepts_usual_spellings(monkeypatch, env, expected):
    from lumen.data.sharing import _env_mask_pii

    monkeypatch.setenv("LUMEN_AI_MASK_PII", env)
    assert _env_mask_pii() is expected
