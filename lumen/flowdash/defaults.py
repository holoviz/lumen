"""Chart constants and field helpers Lumen's chart checks and ``lumen.flowdash.chart_design`` share."""
from __future__ import annotations

import re

# The most categories a bar chart shows, the largest first.
TOP_CATEGORIES = 20


def vega_field(name: str) -> str:
    """``name`` as a Vega-Lite field, which would read a dot or a bracket as a nested property."""
    return re.sub(r"([.\[\]\\])", r"\\\1", name)


def field_column(field: str) -> str:
    """The column a Vega-Lite ``field`` reads, without the escapes ``vega_field`` adds."""
    return re.sub(r"\\(.)", r"\1", field)
