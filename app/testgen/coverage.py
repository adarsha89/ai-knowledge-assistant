"""Coverage, deterministically: which requirements have tests, and which generated scenarios
are already covered by an existing test case (embedding similarity, threshold in Settings).
"""

from collections.abc import Callable, Sequence

from app.domain.corpus import ManualTestCase, Requirement, RequirementDoc
from app.domain.permissions import Role, can_see
from app.testgen.models import CoverageStatus, RequirementCoverage, Scenario, ScenarioMatch

Similarity = Callable[[Sequence[str], Sequence[str]], list[list[float]]]  # rows x cols cosine


def scenario_text(s: Scenario) -> str:
    return f"{s.title}. Given {s.given}. When {s.when}. Then {s.then}"


def case_text(c: ManualTestCase) -> str:
    return f"{c.title}. {c.preconditions} {' '.join(c.steps)}. {c.expected_result}"


def _live(cases: Sequence[ManualTestCase], requirement_id: str) -> list[ManualTestCase]:
    return [c for c in cases if requirement_id in c.requirement_ids and c.status != "obsolete"]


def overview(
    requirements: Sequence[Requirement], cases: Sequence[ManualTestCase]
) -> list[RequirementCoverage]:
    """No model involved: answers "which requirements have no test cases?" exactly."""
    out = []
    for r in requirements:
        live = _live(cases, r.id)
        out.append(
            RequirementCoverage(
                requirement_id=r.id,
                title=r.title,
                status=CoverageStatus.COVERED if live else CoverageStatus.UNCOVERED,
                manual_cases=[c.id for c in live],
                automated_cases=[c.id for c in live if c.automation_tag],
            )
        )
    return out


def compare(
    requirement: Requirement,
    scenarios: Sequence[Scenario],
    cases: Sequence[ManualTestCase],
    similarity: Similarity,
    threshold: float,
) -> RequirementCoverage:
    """Each scenario → its most similar existing case for this requirement, if >= threshold."""
    mine = [s for s in scenarios if requirement.id in s.requirement_ids]
    live = _live(cases, requirement.id)
    scores = (
        similarity([scenario_text(s) for s in mine], [case_text(c) for c in live])
        if (mine and live)
        else [[] for _ in mine]
    )
    matches: list[ScenarioMatch] = []
    for scenario, row in zip(mine, scores, strict=True):
        best = max(range(len(row)), key=row.__getitem__) if row else None
        hit = best is not None and row[best] >= threshold
        matches.append(
            ScenarioMatch(
                scenario=scenario,
                covered_by=live[best].id if hit and best is not None else None,
                similarity=round(row[best], 3) if best is not None else 0.0,
            )
        )
    matched = {m.covered_by for m in matches if m.covered_by}
    if not live:
        status = CoverageStatus.UNCOVERED
    elif all(m.covered_by for m in matches):  # also: nothing generated to compare
        status = CoverageStatus.COVERED
    else:
        status = CoverageStatus.PARTLY  # tests exist, but some scenarios have none
    return RequirementCoverage(
        requirement_id=requirement.id,
        title=requirement.title,
        status=status,
        manual_cases=[c.id for c in live],
        automated_cases=[c.id for c in live if c.automation_tag],
        matches=matches,
        unmatched_cases=[c.id for c in live if c.id not in matched] if matches else [],
    )


def cosine_similarity(embed: Callable[[list[str]], list[list[float]]]) -> Similarity:
    """Similarity from any embeddings function (`Embeddings.embed_documents`)."""

    def score(rows: Sequence[str], cols: Sequence[str]) -> list[list[float]]:
        vectors = embed([*rows, *cols])
        a, b = vectors[: len(rows)], vectors[len(rows) :]
        return [[_cos(x, y) for y in b] for x in a]

    return score


def _cos(x: Sequence[float], y: Sequence[float]) -> float:
    dot = sum(i * j for i, j in zip(x, y, strict=True))
    nx = sum(i * i for i in x) ** 0.5
    ny = sum(j * j for j in y) ** 0.5
    return dot / (nx * ny) if nx and ny else 0.0


class RequirementCatalog:
    """Requirements + manual test cases, filtered by what the caller's role may see."""

    def __init__(self, docs: Sequence[RequirementDoc], cases: Sequence[ManualTestCase]) -> None:
        self._docs, self._cases = list(docs), list(cases)

    @property
    def cases(self) -> list[ManualTestCase]:
        return list(self._cases)  # test cases are `internal`: visible to both roles

    def requirements(self, role: Role) -> dict[str, Requirement]:
        return {r.id: r for d in self._docs if can_see(role, d.access) for r in d.requirements}

    def overview(self, role: Role) -> list[RequirementCoverage]:
        return overview(list(self.requirements(role).values()), self._cases)
