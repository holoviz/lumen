import param

from lumen.analysis import Analysis


class RankByName(Analysis):
    """Rank rows by a column named in a String field parameter."""

    column = param.String(default="amount")

    _field_params = ["column"]

    def __call__(self, pipeline, context):
        return pipeline.data.sort_values(self.column).reset_index(drop=True)


class Cells:
    """Stands in for a domain object such as an AnnData."""

    def __init__(self, n_obs):
        self.n_obs = n_obs


class LoadCells(Analysis):
    """Return a domain object built from the pipeline."""

    def __call__(self, pipeline, context):
        return Cells(len(pipeline.data))
