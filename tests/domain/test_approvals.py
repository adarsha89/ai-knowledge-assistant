from pathlib import Path

import pytest

from app.domain.approvals import ApprovalStatus, ApprovalStore, payload_hash
from app.domain.errors import ApprovalError
from tests.support import ADMIN, QA, FakeClock

PAYLOAD = [{"title": "t", "steps": ["a", "b"]}]


def test_hash_ignores_key_order_but_not_values() -> None:
    assert payload_hash({"a": 1, "b": 2}) == payload_hash({"b": 2, "a": 1})
    assert payload_hash({"a": 1}) != payload_hash({"a": 2})
    assert payload_hash(["a", "b"]) != payload_hash(["b", "a"])


def test_happy_path_is_exactly_once(approvals: ApprovalStore) -> None:
    a = approvals.request("create_test_cases", PAYLOAD, QA)
    assert a.status is ApprovalStatus.PENDING
    assert approvals.decide(a.id, "alice", approve=True).status is ApprovalStatus.APPROVED
    used = approvals.consume(a.id, "create_test_cases", PAYLOAD, QA)
    assert used.status is ApprovalStatus.USED
    with pytest.raises(ApprovalError) as error:
        approvals.consume(a.id, "create_test_cases", PAYLOAD, QA)
    assert error.value.code == "approval_used"


@pytest.mark.parametrize(
    ("approve", "payload", "caller", "code"),
    [
        (None, PAYLOAD, QA, "approval_pending"),  # nobody approved yet
        (False, PAYLOAD, QA, "approval_rejected"),
        (True, [{"title": "t", "steps": ["a", "B"]}], QA, "payload_changed"),
        (True, PAYLOAD, ADMIN, "not_requester"),  # someone else's approval
    ],
)
def test_consume_refusals(
    approvals: ApprovalStore, approve: bool | None, payload: object, caller: object, code: str
) -> None:
    a = approvals.request("create_test_cases", PAYLOAD, QA)
    if approve is not None:
        approvals.decide(a.id, "alice", approve=approve)
    with pytest.raises(ApprovalError) as error:
        approvals.consume(a.id, "create_test_cases", payload, caller)  # type: ignore[arg-type]
    assert error.value.code == code
    assert approvals.audit_log()[-1].event == "refused"


def test_only_the_requester_decides(approvals: ApprovalStore) -> None:
    a = approvals.request("create_test_cases", PAYLOAD, QA)
    with pytest.raises(ApprovalError, match="only the person"):
        approvals.decide(a.id, "mallory", approve=True)
    assert approvals.get(a.id).status is ApprovalStatus.PENDING
    assert approvals.audit_log()[-1].event == "decision_refused"


def test_expiry_applies_to_decision_and_use(approvals: ApprovalStore, clock: FakeClock) -> None:
    late = approvals.request("create_test_cases", PAYLOAD, QA)
    clock.advance(hours=1)
    with pytest.raises(ApprovalError, match="expired"):
        approvals.decide(late.id, "alice", approve=True)
    stale = approvals.request("create_test_cases", PAYLOAD, QA)
    approvals.decide(stale.id, "alice", approve=True)
    clock.advance(minutes=61)
    with pytest.raises(ApprovalError, match="expired"):
        approvals.consume(stale.id, "create_test_cases", PAYLOAD, QA)


def test_failed_write_is_recorded(approvals: ApprovalStore) -> None:
    a = approvals.request("create_test_cases", PAYLOAD, QA)
    approvals.decide(a.id, "alice", approve=True)
    approvals.consume(a.id, "create_test_cases", PAYLOAD, QA)
    approvals.finish(a.id, "alice", ok=False, result="created [] before failing")
    assert approvals.get(a.id).status is ApprovalStatus.FAILED
    assert [e.event for e in approvals.audit_log()] == [
        "requested",
        "approved",
        "write_failed",
    ]


def test_state_survives_a_restart(tmp_path: Path, clock: FakeClock) -> None:
    first = ApprovalStore(tmp_path / "a.db", clock=clock)
    a = first.request("create_test_cases", PAYLOAD, QA)
    second = ApprovalStore(tmp_path / "a.db", clock=clock)  # e.g. the CLI process
    assert second.decide(a.id, "alice", approve=True).status is ApprovalStatus.APPROVED
    assert first.get(a.id).status is ApprovalStatus.APPROVED
    assert [x.id for x in second.list(ApprovalStatus.APPROVED)] == [a.id]


def test_unknown_approval(approvals: ApprovalStore) -> None:
    with pytest.raises(ApprovalError) as error:
        approvals.get("nope")
    assert error.value.code == "approval_not_found"
