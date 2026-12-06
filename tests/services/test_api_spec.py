import pytest

from app.config import PROJECT_ROOT
from app.domain.errors import InvalidArgument
from app.services.api_spec import ApiSpecService, load_operations
from tests.support import QA


@pytest.fixture(scope="module")
def api() -> ApiSpecService:
    return ApiSpecService(load_operations(PROJECT_ROOT / "knowledge" / "api"))


@pytest.mark.parametrize(
    ("query", "first"),
    [
        ("payment status", "getPaymentStatus"),
        ("create refund", "createRefund"),
        ("REQ-REF-002", "getRefund"),
        ("KAN-19", "getPaymentStatus"),
        ("logout", "logout"),
    ],
)
def test_best_match_first(api: ApiSpecService, query: str, first: str) -> None:
    assert api.search(query, QA)[0].operation_id == first


def test_operation_carries_schemas_and_links(api: ApiSpecService) -> None:
    op = api.search("payment status", QA)[0]
    assert (op.method, op.path, op.spec) == (
        "GET",
        "/payments/{paymentId}/status",
        "payments-refunds.yaml",
    )
    assert op.parameters and "200" in op.responses and "REQ-PAY-001" in op.requirement_ids
    assert "$ref" not in str(op.responses)  # resolved


def test_filters(api: ApiSpecService) -> None:
    assert {o.method for o in api.search("cart", QA, method="DELETE")} == {"DELETE"}
    assert {o.spec for o in api.search("order", QA, spec="checkout-orders.yaml")} == {
        "checkout-orders.yaml"
    }


def test_bad_arguments(api: ApiSpecService) -> None:
    with pytest.raises(InvalidArgument, match="unknown spec"):
        api.search("cart", QA, spec="../secrets.yaml")
    with pytest.raises(InvalidArgument):
        api.search("the of", QA)
    assert api.search("kubernetes", QA) == []
