"""Manual test case read service (FR6 `get_test_cases`)."""

from app.domain.corpus import ManualTestCase, Module
from app.domain.permissions import Caller


class TestCaseService:
    __test__ = False  # not a pytest class, despite the name

    def __init__(self, cases: list[ManualTestCase]) -> None:
        self._cases = cases

    def find(
        self, caller: Caller, *, requirement_id: str | None = None, module: Module | None = None
    ) -> list[ManualTestCase]:
        """Test cases are `internal`: visible to both roles."""
        return [
            c
            for c in self._cases
            if (requirement_id is None or requirement_id in c.requirement_ids)
            and (module is None or c.module == module)
        ]
