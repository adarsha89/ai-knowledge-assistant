import pytest
from mcp.server.auth.provider import AccessToken
from pytest_mock import MockerFixture

from app.config import Settings
from app.domain.errors import PermissionDenied
from app.domain.permissions import Caller, DemoUser, Role
from app.mcp.auth import DemoTokenVerifier, fixed_caller, token_caller

USERS = {"qa-token-123": DemoUser(user="alice", role=Role.QA)}


async def test_known_token_becomes_a_role_scope() -> None:
    token = await DemoTokenVerifier(USERS).verify_token("qa-token-123")
    assert token is not None and (token.client_id, token.scopes) == ("alice", ["role:qa"])


@pytest.mark.parametrize("token", ["", "qa-token-12", "qa-token-1234", "QA-TOKEN-123"])
async def test_unknown_tokens_are_refused(token: str) -> None:
    assert await DemoTokenVerifier(USERS).verify_token(token) is None


def test_token_caller_reads_the_verified_token(mocker: MockerFixture) -> None:
    fake = AccessToken(
        token="t",
        client_id="alice",
        scopes=["role:admin"],
    )
    mocker.patch("app.mcp.auth.get_access_token", return_value=fake)
    assert token_caller() == Caller("alice", Role.ADMIN)


@pytest.mark.parametrize("scopes", [[], ["role:root"], ["role:qa", "role:admin"]])
def test_token_caller_refuses_missing_or_odd_roles(
    mocker: MockerFixture, scopes: list[str]
) -> None:
    token = (
        None
        if not scopes
        else AccessToken(
            token="t",
            client_id="a",
            scopes=scopes,
        )
    )
    mocker.patch("app.mcp.auth.get_access_token", return_value=token)
    with pytest.raises(PermissionDenied):
        token_caller()


def test_fixed_caller_is_the_launchers_choice() -> None:
    assert fixed_caller("bob", Role.QA)() == Caller("bob", Role.QA)


def test_demo_tokens_come_from_env_and_are_never_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_DEMO_USERS", '{"admin-secret-999": {"user": "root", "role": "admin"}}')
    s = Settings()
    assert s.demo_users["admin-secret-999"].role is Role.ADMIN
    assert "admin-secret-999" not in repr(s) and "admin-secret-999" not in s.model_dump_json()


def test_bad_demo_user_entries_fail_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_DEMO_USERS", '{"t": {"user": "x", "role": "superuser"}}')
    with pytest.raises(ValueError, match="role"):
        Settings()
