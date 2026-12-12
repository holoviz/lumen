"""Moved to :mod:`lumen.data.sql_review`; this alias keeps existing imports and patches working."""
import sys

from typing import TYPE_CHECKING

from ..data import sql_review as _sql_review

if TYPE_CHECKING:
    from ..data.sql_review import *  # noqa: F403

sys.modules[__name__] = _sql_review
