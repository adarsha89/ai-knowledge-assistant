from collections.abc import Callable
from contextlib import AbstractAsyncContextManager

import pytest
from mcp import ClientSession
from mcp.shared.memory import create_connected_server_and_client_session

from app.domain.permissions import Role
from app.mcp.auth import fixed_caller
from app.mcp.server import Services, build_server

Connect = Callable[[Role], AbstractAsyncContextManager[ClientSession]]


@pytest.fixture
def connect(services: Services) -> Connect:
    """An in-memory MCP client session (real protocol, no sockets) as a given role.

    Use it as `async with connect(Role.QA) as qa:` inside the test: the session runs an anyio
    task group, which must start and stop in the same task (a yield fixture would not).
    """

    def session(role: Role) -> AbstractAsyncContextManager[ClientSession]:
        server = build_server(services, fixed_caller("alice", role))
        return create_connected_server_and_client_session(server)

    return session
