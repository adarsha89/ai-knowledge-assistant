"""Approval state for consequential writes (FR6): preview → human approval → one write.

SQLite (stdlib) keeps pending approvals and the audit log across restarts and between the
MCP server and the approval CLI/API. Clock and id generation are injected for tests.
"""

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.domain.errors import ApprovalError
from app.domain.permissions import Caller, Role

Clock = Callable[[], datetime]


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    USED = "used"  # consumed by exactly one write
    FAILED = "failed"  # consumed, but the write failed: request a new preview


class Approval(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    action: str
    payload_hash: str
    payload: Any
    requested_by: str
    role: Role
    status: ApprovalStatus
    created_at: datetime
    expires_at: datetime
    decided_by: str | None = None
    decided_at: datetime | None = None
    result: str | None = None


class AuditEvent(BaseModel):
    at: datetime
    event: str
    approval_id: str | None
    user: str
    detail: str


def payload_hash(payload: Any) -> str:
    """Canonical JSON → SHA-256: any change to the payload changes the hash."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY, action TEXT NOT NULL, payload_hash TEXT NOT NULL,
    payload TEXT NOT NULL, requested_by TEXT NOT NULL, role TEXT NOT NULL,
    status TEXT NOT NULL, created_at TEXT NOT NULL, expires_at TEXT NOT NULL,
    decided_by TEXT, decided_at TEXT, result TEXT);
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, event TEXT NOT NULL,
    approval_id TEXT, user TEXT NOT NULL, detail TEXT NOT NULL);
"""


class ApprovalStore:
    def __init__(
        self,
        path: Path,
        *,
        ttl: timedelta = timedelta(hours=1),
        clock: Clock = lambda: datetime.now(UTC),
        new_id: Callable[[], str] = lambda: uuid.uuid4().hex,
    ) -> None:
        self._path, self._ttl, self._clock, self._new_id = path, ttl, clock, new_id
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._path)
        db.row_factory = sqlite3.Row
        try:
            with db:  # commit on success, roll back on error
                yield db
        finally:
            db.close()

    def audit(self, event: str, user: str, detail: str, approval_id: str | None = None) -> None:
        with self._db() as db:
            db.execute(
                "INSERT INTO audit (at, event, approval_id, user, detail) VALUES (?, ?, ?, ?, ?)",
                (self._clock().isoformat(), event, approval_id, user, detail),
            )

    def audit_log(self) -> list[AuditEvent]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM audit ORDER BY seq").fetchall()
        return [AuditEvent(**{k: row[k] for k in AuditEvent.model_fields}) for row in rows]

    def request(self, action: str, payload: Any, caller: Caller) -> Approval:
        now = self._clock()
        approval = Approval(
            id=self._new_id(),
            action=action,
            payload_hash=payload_hash(payload),
            payload=payload,
            requested_by=caller.user,
            role=caller.role,
            status=ApprovalStatus.PENDING,
            created_at=now,
            expires_at=now + self._ttl,
        )
        with self._db() as db:
            db.execute(
                "INSERT INTO approvals (id, action, payload_hash, payload, requested_by, role,"
                " status, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    approval.id,
                    action,
                    approval.payload_hash,
                    json.dumps(payload),
                    caller.user,
                    caller.role.value,
                    approval.status.value,
                    now.isoformat(),
                    approval.expires_at.isoformat(),
                ),
            )
        self.audit("requested", caller.user, f"{action} {approval.payload_hash[:12]}", approval.id)
        return approval

    def get(self, approval_id: str) -> Approval:
        with self._db() as db:
            row = db.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        if row is None:
            raise ApprovalError("approval_not_found", f"approval {approval_id!r} not found")
        data = dict(row)
        data["payload"] = json.loads(data["payload"])
        return Approval(**data)

    def list(self, status: ApprovalStatus | None = None) -> list[Approval]:
        with self._db() as db:
            ids = [r["id"] for r in db.execute("SELECT id FROM approvals ORDER BY created_at")]
        found = [self.get(i) for i in ids]
        return [a for a in found if status is None or a.status is status]

    def _expired(self, approval: Approval) -> bool:
        return self._clock() >= approval.expires_at

    def decide(self, approval_id: str, user: str, *, approve: bool) -> Approval:
        """A person's decision (CLI now, API/UI in Step 6). Only the requester decides."""
        try:
            approval = self.get(approval_id)
            if approval.requested_by != user:
                raise ApprovalError("not_requester", "only the person who asked can decide")
            if approval.status is not ApprovalStatus.PENDING:
                raise ApprovalError(f"approval_{approval.status}", f"approval is {approval.status}")
            if self._expired(approval):
                raise ApprovalError("approval_expired", "approval expired: request a new preview")
        except ApprovalError as error:
            self.audit("decision_refused", user, error.code, approval_id)
            raise
        status = ApprovalStatus.APPROVED if approve else ApprovalStatus.REJECTED
        with self._db() as db:
            db.execute(
                "UPDATE approvals SET status = ?, decided_by = ?, decided_at = ? WHERE id = ?",
                (status.value, user, self._clock().isoformat(), approval_id),
            )
        self.audit(status.value, user, approval.action, approval_id)
        return self.get(approval_id)

    def consume(self, approval_id: str, action: str, payload: Any, caller: Caller) -> Approval:
        """Exactly-once: the approved, unexpired, unchanged payload of the same person."""
        try:
            approval = self.get(approval_id)
            problem = None
            if approval.action != action or approval.requested_by != caller.user:
                problem = ("not_requester", "this approval belongs to another request")
            elif approval.status is not ApprovalStatus.APPROVED:
                problem = (f"approval_{approval.status}", f"approval is {approval.status}")
            elif self._expired(approval):
                problem = ("approval_expired", "approval expired: request a new preview")
            elif approval.payload_hash != payload_hash(payload):
                problem = ("payload_changed", "payload differs from the approved preview")
            if problem:
                raise ApprovalError(*problem)
            with self._db() as db:
                updated = db.execute(
                    "UPDATE approvals SET status = 'used' WHERE id = ? AND status = 'approved'",
                    (approval_id,),
                ).rowcount
            if updated != 1:  # another call consumed it between our read and update
                raise ApprovalError("approval_used", "approval already used")
        except ApprovalError as error:
            self.audit("refused", caller.user, error.code, approval_id)
            raise
        return self.get(approval_id)

    def finish(self, approval_id: str, user: str, *, ok: bool, result: str) -> None:
        status = ApprovalStatus.USED if ok else ApprovalStatus.FAILED
        with self._db() as db:
            db.execute(
                "UPDATE approvals SET status = ?, result = ? WHERE id = ?",
                (status.value, result, approval_id),
            )
        self.audit("write_succeeded" if ok else "write_failed", user, result, approval_id)
