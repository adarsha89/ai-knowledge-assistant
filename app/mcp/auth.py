"""Who is calling the MCP server: demo bearer tokens over HTTP, the launcher's choice on stdio."""

from collections.abc import Callable, Mapping

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken

from app.domain.errors import PermissionDenied
from app.domain.permissions import Caller, DemoUser, Role, find_demo_user

CallerProvider = Callable[[], Caller]
_ROLE_SCOPE = "role:"


class DemoTokenVerifier:
    """FR7: the role comes from the authenticated request (APP_DEMO_USERS), never the chat."""

    def __init__(self, users: Mapping[str, DemoUser]) -> None:
        self._users = dict(users)

    async def verify_token(self, token: str) -> AccessToken | None:
        user = find_demo_user(token, self._users)
        if user is None:
            return None
        return AccessToken(token=token, client_id=user.user, scopes=[f"{_ROLE_SCOPE}{user.role}"])


def token_caller() -> Caller:
    """HTTP transport: the bearer middleware has already verified the token."""
    token = get_access_token()
    roles = [s.removeprefix(_ROLE_SCOPE) for s in (token.scopes if token else [])]
    if token is None or len(roles) != 1 or roles[0] not in Role:
        raise PermissionDenied("no valid demo token")
    return Caller(user=token.client_id, role=Role(roles[0]))


def fixed_caller(user: str, role: Role) -> CallerProvider:
    """stdio transport: one local person launched the server and chose who they are."""
    caller = Caller(user=user, role=role)
    return lambda: caller
