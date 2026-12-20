"""Intersect live host authorization with stored owner and reader grants."""

from collections.abc import Callable
from dataclasses import dataclass

from .models import DocumentError


@dataclass(frozen=True, slots=True)
class Access:
    """The host returns None on denial, even for an authenticated principal.

    Check project membership and any applicable collection/document restrictions
    on every call. Write permits publication by the owner. Hosts can also
    grant owners management only, or authorize an admin to manage readable
    resources and recover trash. None of these flags bypasses a read rule.
    """

    principal: str
    write: bool = False
    admin: bool = False
    manage_own: bool = False

    @property
    def identified(self) -> bool:
        return isinstance(self.principal, str) and bool(self.principal.strip())


# project, collection (None when creating), document (None for collection operations)
Authorize = Callable[[str, str | None, str | None], Access | None]


def unavailable() -> DocumentError:
    return DocumentError('unavailable', 'Unknown or unavailable document.')


@dataclass(frozen=True, slots=True)
class Policy:
    """Private and assistant-off by default. Management rights do not grant read access."""

    readers: frozenset[str] = frozenset()
    assistant: bool = False

    def __post_init__(self):
        if not isinstance(self.readers, frozenset) or not all(isinstance(r, str) and r.strip() for r in self.readers):
            raise ValueError('Specify a frozenset of reader identities.')
        if type(self.assistant) is not bool:
            raise ValueError('Specify a boolean assistant grant.')

    def allows(
        self, access: Access | None, owner: str, *, write: bool = False,
        assistant: bool = False, restriction: 'Policy | None' = None,
    ) -> bool:
        if not access or not access.identified:
            return False
        if write and (access.write is not True or access.principal != owner):
            return False
        for grant in (self, restriction):
            if grant is None:
                continue
            if access.principal != owner and access.principal not in grant.readers:
                return False
            if assistant and not grant.assistant:
                return False
        return True
