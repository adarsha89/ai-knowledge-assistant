import pytest

from app.ingestion.redaction import REDACTED, is_secret_file, redact


def test_pf7_payfast_key_is_redacted() -> None:
    text, count = redact("PAYFAST_API_KEY=pf_test_FAKE_9f8e7d6c5b4a39281706f5e4d3c2b1a0")
    assert "pf_test_FAKE" not in text and REDACTED in text and count == 1


def test_d5_public_demo_password_is_kept() -> None:
    line = "standard: { username: 'standard_user', password: 'secret_sauce' }"
    assert redact(line) == (line, 0)


@pytest.mark.parametrize(
    "secret",
    [
        "password: 'hunter2hunter2'",
        'apiKey = "abcd1234efgh"',
        "ghp_" + "a" * 36,
        "AKIA" + "B" * 16,
        "ATATT3xFfGF0" + "c" * 30,
        "-----BEGIN RSA PRIVATE KEY-----\nMIIE\n-----END RSA PRIVATE KEY-----",
    ],
)
def test_token_shapes_are_redacted(secret: str) -> None:
    text, count = redact(f"before {secret} after")
    assert count >= 1 and REDACTED in text


def test_code_that_mentions_password_is_untouched() -> None:
    line = "await loginPage.login(user.username, user.password);"
    assert redact(line) == (line, 0)


@pytest.mark.parametrize(
    ("path", "secret"),
    [
        (".env", True),
        ("config/.env.local", True),
        ("id_rsa", True),
        ("certs/a.pem", True),
        ("config/env.ts", False),
        ("tests/login.spec.ts", False),
    ],
)
def test_secret_files_are_recognised(path: str, secret: bool) -> None:
    assert is_secret_file(path) is secret
