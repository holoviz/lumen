"""The Lumen analyses the demo registers for ``Lumen/analysis`` nodes."""
import pandas as pd
import param

from lumen.ai.analysis import Analysis

# Paths of the example's sources, relative to this directory, and who may run each analysis.
DATA = ["data/flights", "data/weather.db"]
ANALYSIS_ACCESS = {"delay_profile": {"allow_groups": ["analysts"]}}


class DelayProfile(Analysis):
    """
    Split departures into delay bands, with the share of all scheduled departures in each.

    Give it one row per flight, or rows counted in a ``flights`` column such as
    ``SELECT dep_delay, COUNT(*) AS flights ... GROUP BY dep_delay``, which keeps
    the analysis's input small however many flights it covers.
    """

    columns = ["dep_delay"]

    on_time_minutes = param.Integer(default=15, bounds=(0, 44), doc="The delay up to which a departure counts as on time, below the 45 minute band edge.")

    def __call__(self, pipeline, context):
        data = pipeline.data
        delay = data["dep_delay"]
        weights = data["flights"] if "flights" in data else pd.Series(1, index=data.index)
        late = self.on_time_minutes
        labels = [f"On time ({late} min or less)", f"{late} to 45 min late", "45 min to 2 h late", "More than 2 h late"]
        bands = pd.cut(delay, bins=[-float("inf"), late, 45, 120, float("inf")], labels=labels)
        counts = weights.groupby(bands, observed=False).sum().reindex(labels, fill_value=0)
        counts = counts.rename_axis("band").reset_index(name="flights")
        counts["band"] = counts["band"].astype(str)
        cancelled = pd.DataFrame({"band": ["Cancelled"], "flights": [int(weights[delay.isna()].sum())]})
        frame = pd.concat([counts, cancelled], ignore_index=True)
        frame["share"] = frame["flights"] / max(int(frame["flights"].sum()), 1)
        frame.insert(0, "order", range(len(frame)))
        return frame


ANALYSES = {"delay_profile": DelayProfile}
