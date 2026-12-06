"""FR7 roles and what each one may see. Deny by default: an unknown access value is hidden."""

import hmac
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from app.domain.corpus import Access


class Role(StrEnum):
    QA = "qa"
    ADMIN = "admin"


_VISIBLE: Mapping[Role, frozenset[Access]] = {
    Role.QA: frozenset({Access.PUBLIC, Access.INTERNAL}),
    Role.ADMIN: frozenset(Access),
}


def visible_access(role: Role) -> frozenset[Access]:
    return _VISIBLE[role]


def can_see(role: Role, access: object) -> bool:
    """True only for a known access value the role is allowed: missing or odd values deny."""
    try:
        return Access(str(access)) in _VISIBLE[role]
    except ValueError:
        return False


@dataclass(frozen=True)
class Caller:
    """Who is calling, from the transport (token or local launch), never from model output."""

    user: str
    role: Role


class DemoUser(BaseModel):
    """One entry of APP_DEMO_USERS: {"<token>": {"user": "alice", "role": "qa"}}."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    user: str = Field(pattern=r"^[a-z][a-z0-9._-]{1,39}$")
    role: Role


def find_demo_user(token: str, users: Mapping[str, DemoUser]) -> DemoUser | None:
    """The demo user a bearer token belongs to (MCP over HTTP and the API share this)."""
    found = None
    for known, user in users.items():
        # constant-time compare, and no early exit: timing doesn't reveal a matching prefix
        if hmac.compare_digest(token.encode(), known.encode()):
            found = user
    return found
