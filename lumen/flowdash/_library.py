"""Register the library once, when FlowDash or a headless client requests its components."""

from .analysis import ANALYSIS_ID, AnalysisNode
from .nodes import COMPONENTS
from .project import register_sections
from .save_metric import register_action
from .transforms import TRANSFORM_COMPONENTS
from .views import alias_former_views, register_chart_hooks

__all__ = ["COMPONENTS"]

COMPONENTS.update(TRANSFORM_COMPONENTS)
COMPONENTS[ANALYSIS_ID] = AnalysisNode

register_sections()
alias_former_views()
register_chart_hooks()
register_action()
