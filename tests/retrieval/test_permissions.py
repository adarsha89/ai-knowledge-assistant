import pytest

from app.domain.corpus import Access
from app.domain.permissions import Role, can_see, visible_access


def test_qa_sees_public_and_internal_only() -> None:
    assert visible_access(Role.QA) == {Access.PUBLIC, Access.INTERNAL}


def test_admin_sees_everything() -> None:
    assert visible_access(Role.ADMIN) == set(Access)


@pytest.mark.parametrize("value", [None, "", "secret", "RESTRICTED ", 3])
@pytest.mark.parametrize("role", list(Role))
def test_unknown_or_missing_access_is_denied(role: Role, value: object) -> None:
    assert can_see(role, value) is False


def test_restricted_is_hidden_from_qa() -> None:
    assert not can_see(Role.QA, "restricted")
    assert can_see(Role.ADMIN, "restricted")
