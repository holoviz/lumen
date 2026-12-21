"""
Evaluation contracts for Lumen agents.

The case, result, pricing and subject modules only need Lumen itself, so a
subject such as ``lumen.agent.evals.FlowDashSubject`` can implement them
without the optional dependencies. Scoring, the runner and the BIRD suite
need pydantic-evals: ``pip install "lumen[evals]"``.
"""

MISSING_EXTRA = 'lumen.evals scoring and running need pydantic-evals; install it with `pip install "lumen[evals]"`.'
