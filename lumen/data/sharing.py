"""
How much of the data Lumen AI shows the LLM.

``share`` sets the level for every prompt: ``"sample"`` sends row values,
value counts, ranges and chart images, as Lumen always has; ``"schema"``
sends table and column names, types, row counts and null fractions, but no
values; ``"none"`` sends table and column names and row counts only. Queries still run on
the full data locally, so answers, tables and charts are unaffected; only
what the model reads to write SQL and explanations changes.

``mask_pii`` withholds the values of columns that look like personal data
(emails, phone numbers, names, addresses, ID numbers) even at ``"sample"``.

Both start from the ``LUMEN_AI_SHARE`` and ``LUMEN_AI_MASK_PII`` environment
variables and can be set with ``lumen.notebook.configure``.
"""
from __future__ import annotations

import os
import re
import warnings

from collections.abc import Iterable
from itertools import pairwise
from typing import Any

import pandas as pd
import param

SHARE_LEVELS = ("sample", "schema", "none")

MASK = "<masked>"

# Column names that hold personal data, matched against the name's words,
# e.g. "customer_email" or "BillingAddress"
_PII_NAME_WORDS = {
    "address", "birthdate", "birthday", "dob", "email", "firstname", "fullname",
    "iban", "lastname", "mobile", "passport", "phone", "postcode", "ssn",
    "street", "surname", "telephone", "zipcode",
}
_PII_NAME_PAIRS = {
    ("birth", "date"), ("credit", "card"), ("card", "number"), ("date", "birth"), ("of", "birth"), ("first", "name"),
    ("full", "name"), ("ip", "address"), ("last", "name"), ("social", "security"),
    ("zip", "code"), ("postal", "code"),
}
_PII_VALUE = re.compile(
    r"^\s*(?:"
    r"[\w.+-]+@[\w-]+\.[\w.-]+"            # email
    r"|\+?\d[\d\s().-]{7,}\d"              # phone number
    r"|\d{3}-\d{2}-\d{4}"                  # US social security number
    r"|(?:\d{1,3}\.){3}\d{1,3}"            # IPv4 address
    r")\s*$"
)


def _env_share() -> str:
    value = os.environ.get("LUMEN_AI_SHARE", "").strip().lower() or "sample"
    if value not in SHARE_LEVELS:
        # A typo must not break import lumen.ai, nor share more than meant
        warnings.warn(
            f"LUMEN_AI_SHARE={value!r} is not one of {', '.join(SHARE_LEVELS)}; sharing nothing (\"none\").",
            stacklevel=2,
        )
        return "none"
    return value


def _env_mask_pii() -> bool:
    value = os.environ.get("LUMEN_AI_MASK_PII", "").strip().lower()
    if value in ("", "0", "false", "no", "off"):
        return False
    if value not in ("1", "true", "yes", "on"):
        # A mistyped privacy flag masks rather than silently not masking
        warnings.warn(f"LUMEN_AI_MASK_PII={value!r} is not a yes or no; masking personal data.", stacklevel=2)
    return True


class DataSharing(param.Parameterized):

    share = param.Selector(default=_env_share(), objects=list(SHARE_LEVELS), doc="""
        What of the data prompts may contain: "sample" (values), "schema"
        (structure without values) or "none" (names and row counts only).""")

    mask_pii = param.Boolean(default=_env_mask_pii(), doc="""
        Withhold the values of columns that look like personal data.""")


sharing = DataSharing()


def _name_words(name: str) -> list[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))
    return [word for word in re.split(r"[^a-z0-9]+", spaced.lower()) if word]


def looks_like_pii(column: str, values: Iterable[Any] = ()) -> bool:
    """Whether a column's name, or most of the given values, look like personal data."""
    words = _name_words(column)
    if _PII_NAME_WORDS & set(words) or _PII_NAME_WORDS & {"".join(words)}:
        return True
    if any(pair in _PII_NAME_PAIRS for pair in pairwise(words)):
        return True
    strings = [value for value in values if isinstance(value, str)][:50]
    return bool(strings) and sum(bool(_PII_VALUE.match(value)) for value in strings) > len(strings) / 2


def shares_values(column: str | None = None, values: Iterable[Any] = ()) -> bool:
    """Whether row values, of one column if given, may appear in a prompt."""
    if sharing.share != "sample":
        return False
    return column is None or not (sharing.mask_pii and looks_like_pii(column, values))


def pii_columns(df: pd.DataFrame) -> list:
    """The columns of df whose name or first values look like personal data."""
    sample = df.head(50)
    # Every column: personal data also sits in pandas string and category columns
    return [col for col in df.columns if looks_like_pii(col, sample[col].dropna().tolist())]


def masked(df: pd.DataFrame, also: Iterable[Any] = ()) -> tuple[pd.DataFrame, list]:
    """
    df with the values of its personal-data columns, by :func:`pii_columns`,
    masked if masking is on, and the labels of the columns masked; also
    those in ``also``, e.g. a renamed column read from one.
    """
    if not sharing.mask_pii:
        return df, []
    also = set(also)
    found = set(pii_columns(df))
    labels = [col for col in df.columns if col in also or col in found]
    if not labels:
        return df, []
    df = df.astype({col: object for col in labels})
    df[labels] = MASK
    return df, labels


def mask_frame(df: pd.DataFrame) -> pd.DataFrame:
    """A copy of df with the values of personal-data columns masked, if masking is on."""
    return masked(df)[0]
