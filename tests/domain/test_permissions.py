import pytest

from app.domain.permissions import DemoUser, Role, find_demo_user

USERS = {"qa-token-123": DemoUser(user="alice", role=Role.QA)}


def test_a_known_token_finds_its_user() -> None:
    assert find_demo_user("qa-token-123", USERS) == USERS["qa-token-123"]


@pytest.mark.parametrize("token", ["", "qa-token-12", "qa-token-1234", "QA-TOKEN-123"])
def test_anything_else_finds_nobody(token: str) -> None:
    assert find_demo_user(token, USERS) is None
