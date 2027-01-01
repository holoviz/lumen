import numpy as np
import pandas as pd
import pytest

from lumen.data.quality import lint_data
from lumen.data.utils import PROFILE_SAMPLE_ROWS


class TestLintData:
    """Deterministic data-quality findings used to drive SQLAgent's cleaning pass."""

    def test_clean_frame_reports_nothing(self):
        df = pd.DataFrame({
            "id": range(20),
            "category": ["a", "b"] * 10,
            "value": [float(i) for i in range(20)],
        })
        assert lint_data(df) == []

    def test_empty_frame_reports_nothing(self):
        assert lint_data(pd.DataFrame({"a": [], "b": []})) == []

    def test_nulls_reported_with_percentage(self):
        df = pd.DataFrame({"value": [1.0] * 90 + [None] * 10, "other": range(100)})
        findings = lint_data(df)
        assert any('Missing values' in f and '"value" (10.0% null)' in f for f in findings)

    def test_nulls_below_threshold_ignored(self):
        """One missing value in a thousand is not worth an extra LLM round trip."""
        df = pd.DataFrame({"value": [1.0] * 999 + [None]})
        assert not any("Missing values" in f for f in lint_data(df))

    def test_duplicate_rows_reported(self):
        df = pd.DataFrame({"a": [1, 1, 2, 3], "b": ["x", "x", "y", "z"]})
        findings = lint_data(df)
        assert any("1 of 4 rows are exact duplicates" in f for f in findings)

    def test_duplicates_judged_on_whole_rows_when_columns_given(self):
        """Records that only agree on the reported columns are not duplicates."""
        df = pd.DataFrame({"id": [1, 2, 3], "species": ["a", "a", "b"], "mass": [10, 10, 20]})
        assert not any("duplicates" in f for f in lint_data(df, columns={"species", "mass"}))
        repeated = pd.concat([df, df.iloc[[0]]])
        assert any("1 of 4 rows are exact duplicates" in f for f in lint_data(repeated, columns={"species"}))

    def test_columns_limit_per_column_checks(self):
        df = pd.DataFrame({"temp": [12.5, 13.0, 14.0], "unused": [-9999.0, 1.0, -9999.0]})
        assert lint_data(df, actionable_only=True, columns={"temp"}) == []

    def test_sentinel_numbers_reported(self):
        df = pd.DataFrame({"temp": [12.5, 13.0, -9999.0, 14.0, -9999.0, 15.0]})
        findings = lint_data(df)
        assert any("Placeholder numbers" in f and '"temp" (2 rows)' in f for f in findings)

    def test_sentinel_inside_value_range_not_reported(self):
        # Customer 9999 is an ordinary id among ids 12 to 21390, not a placeholder
        df = pd.DataFrame({
            "customer_id": [12, 845, 9999, 9999, 15020, 21390],
            "revenue": [80.0, 35.5, 60.0, 67.36, 20.0, 41.0],
        })
        assert not any("Placeholder numbers" in f for f in lint_data(df))

    def test_sentinel_message_names_only_flagged_values(self):
        # 9999 sits inside the range of the other values, so only -9999 is a placeholder
        df = pd.DataFrame({"x": [-9999, 5, 9999, 20000, 30]})
        findings = [f for f in lint_data(df) if "Placeholder numbers" in f]
        assert len(findings) == 1
        assert "[-9999]" in findings[0]
        assert "9999," not in findings[0].replace("-9999", "")

    def test_sentinel_nullable_dtype_reported(self):
        df = pd.DataFrame({"a": pd.array([1, 2, None, -9999, 5], dtype="Int64")})
        assert any('"a" (1 rows)' in f for f in lint_data(df))

    def test_sentinel_only_column_reported(self):
        df = pd.DataFrame({"reading": [-9999.0, -9999.0, None]})
        findings = lint_data(df)
        assert any("Placeholder numbers" in f and '"reading" (2 rows)' in f for f in findings)

    def test_untrimmed_and_empty_text_reported(self):
        df = pd.DataFrame({"name": ["alice", " bob ", "", "dave"]})
        findings = lint_data(df)
        assert any("Untrimmed or empty text" in f and "1 padded, 1 empty" in f for f in findings)

    def test_numbers_stored_as_text_reported(self):
        df = pd.DataFrame({"amount": ["1.5", "2.5", "3.5", "4.5"]})
        findings = lint_data(df)
        assert any("Numbers stored as text" in f and '"amount"' in f for f in findings)

    def test_genuine_text_not_flagged_as_numeric(self):
        df = pd.DataFrame({"name": ["alice", "bob", "carol", "dave"]})
        assert not any("Numbers stored as text" in f for f in lint_data(df))

    def test_constant_column_reported(self):
        df = pd.DataFrame({"region": ["north"] * 10, "value": range(10)})
        findings = lint_data(df)
        assert any("Constant column" in f and '"region"' in f for f in findings)

    def test_single_row_frame_reports_no_constant_columns(self):
        """Every column of a one-row result is trivially constant."""
        df = pd.DataFrame({"a": [1], "b": ["x"]})
        assert not any("Constant column" in f for f in lint_data(df))

    def test_iqr_outliers_reported(self):
        df = pd.DataFrame({"revenue": [float(i) for i in range(50)] + [100000.0]})
        findings = lint_data(df)
        assert any("IQR outliers" in f and '"revenue" (1 outside' in f for f in findings)

    def test_degenerate_iqr_column_reports_no_outliers(self):
        """A flag-shaped column has a zero IQR, where Tukey fences flag every
        minority value; skipping it is deliberate, not an oversight."""
        df = pd.DataFrame({"is_active": [0.0] * 50 + [1.0]})
        assert not any("IQR outliers" in f for f in lint_data(df))

    def test_uniform_numeric_column_has_no_outliers(self):
        df = pd.DataFrame({"value": [float(i) for i in range(100)]})
        assert not any("IQR outliers" in f for f in lint_data(df))

    def test_ordinary_random_data_reports_nothing(self):
        """The property the cleaning pass depends on: clean data costs no LLM call.
        At the usual 1.5 IQR fence a gaussian column always reports outliers."""
        rng = np.random.default_rng(0)
        df = pd.DataFrame({
            "measure": rng.normal(size=5000),
            "count": rng.integers(0, 100, size=5000),
            "label": rng.choice(["alpha", "beta", "gamma"], size=5000),
        })
        assert lint_data(df) == []

    def test_large_frame_notes_that_counts_are_sampled(self):
        df = pd.DataFrame({
            "value": [1.0] * (PROFILE_SAMPLE_ROWS * 2),
            "flag": [None] * (PROFILE_SAMPLE_ROWS * 2),
        })
        findings = lint_data(df)
        assert findings
        assert findings[-1].startswith(f"Counts above come from a random {PROFILE_SAMPLE_ROWS}-row sample")

    def test_capped_prefix_skips_order_sensitive_checks_and_notes_it(self):
        """The first rows of a sorted result are often constant in the sort key
        and need not resemble the rest, so a capped preview cannot support a
        constant-column or outlier verdict."""
        df = pd.DataFrame({
            "region": ["a"] * 50,
            "revenue": [float(i) for i in range(49)] + [100000.0],
            "flag": [None] * 50,
        })
        assert any("Constant column" in f for f in lint_data(df))
        findings = lint_data(df, capped=True)
        assert not any("Constant column" in f or "IQR outliers" in f for f in findings)
        assert any("Missing values" in f for f in findings)
        assert findings[-1].startswith("Counts above come from only the first 50 rows of the result in query order")

    def test_constant_and_outlier_findings_are_not_actionable(self):
        """Filtering to one region then grouping is an ordinary query, not a defect:
        it must be reported without provoking a rewrite that drops the column."""
        df = pd.DataFrame({
            "region": ["north"] * 40,
            "month": list(range(40)),
            "revenue": [100.0 + i for i in range(40)],
        })
        assert any("Constant column" in f for f in lint_data(df))
        assert lint_data(df, actionable_only=True) == []

    def test_actionable_findings_still_reported(self):
        df = pd.DataFrame({"name": ["alice", " bob ", "", "dave"]})
        assert any("Untrimmed" in f for f in lint_data(df, actionable_only=True))

    def test_unhashable_values_do_not_raise(self):
        """A geometry or list column must not break a query that already succeeded."""
        df = pd.DataFrame({"geom": [[1, 2], [3, 4], [1, 2]], "value": [1.0, 2.0, 3.0]})
        assert isinstance(lint_data(df), list)

    def test_findings_cap_the_columns_they_name(self):
        df = pd.DataFrame({f"c{i}": ["  padded  "] * 5 for i in range(20)})
        finding = next(f for f in lint_data(df) if "Untrimmed" in f)
        assert "and 12 more columns" in finding

    def test_every_column_is_checked_even_when_not_all_are_named(self):
        """The cap is on the finding's wording, not on how much is inspected:
        all 20 columns are counted, only the first 8 are named."""
        df = pd.DataFrame({f"c{i}": [1.0] * 90 + [None] * 10 for i in range(20)})
        finding = next(f for f in lint_data(df) if "Missing values" in f)
        assert finding.startswith("Missing values in 20 column(s):")
        assert "and 12 more columns" in finding


def test_lint_data_short_frames_keep_their_findings():
    # A single row has no duplicates and too few rows for outliers.
    df_small = pd.DataFrame({"a": [1.0], "b": [2], "txt": ["x"]})
    findings = lint_data(df_small)
    assert not any("duplicate" in f.lower() for f in findings)
    assert not any("outlier" in f.lower() for f in findings)
    df_outlier = pd.DataFrame({"v": [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 100.0]})
    assert any("outlier" in f.lower() for f in lint_data(df_outlier))

    # Whitespace findings count every padded or empty string, whatever the frame size.
    base_rows = [" ok ", "", "   ", "clean", None, 42]
    df_le = pd.DataFrame({"s": pd.Series(base_rows * 10, dtype=object)})
    df_gt = pd.DataFrame({"s": pd.Series(base_rows * 20, dtype=object)})
    assert lint_data(df_le, actionable_only=True) == [
        'Missing values in 1 column(s): "s" (16.7% null).',
        "54 of 60 rows are exact duplicates of an earlier row.",
        'Untrimmed or empty text in "s" (20 padded, 20 empty).',
    ]
    assert lint_data(df_gt, actionable_only=True) == [
        'Missing values in 1 column(s): "s" (16.7% null).',
        "114 of 120 rows are exact duplicates of an earlier row.",
        'Untrimmed or empty text in "s" (40 padded, 40 empty).',
    ]
