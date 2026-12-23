import asyncio

from instructor.utils import disable_pydantic_error_url


class UserCancelledError(Exception):
    """
    Raised when user rejects execution.
    """

class LlmSetupError(Exception):
    """
    Raised when an error occurs during the setup of the LLM.
    """


class MissingContextError(Exception):
    """Raise to indicate missing context for a query."""


class DeterministicError(Exception):
    """
    Raised for failures that regenerating the LLM output cannot fix,
    e.g. a cataloged table the engine cannot resolve.
    """


class RequestBudgetExceededError(Exception):
    """
    Raised when a request has spent its LLM-call or wall-time budget.

    Unrecoverable by design: retrying would spend more of the budget it
    reports as exhausted.
    """


UNRECOVERABLE_ERRORS = (
    ImportError,
    DeterministicError,
    LlmSetupError,
    RecursionError,
    MissingContextError,
    asyncio.CancelledError,
    UserCancelledError,
    RequestBudgetExceededError,
)

disable_pydantic_error_url()
