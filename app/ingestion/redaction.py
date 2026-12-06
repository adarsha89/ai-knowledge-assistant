"""Never ingest secrets: skip secret files, redact token-like strings (FR1)."""

import re
from pathlib import PurePosixPath

REDACTED = "[REDACTED]"

# D5 (2026-12-05): documented public demo values that are NOT secrets. Keep this list tiny,
# reviewed, and covered by a test. Never add a value that grants access to a real system.
PUBLIC_DEMO_VALUES = frozenset({"secret_sauce"})  # SauceDemo's published demo password

_TOKEN_PATTERNS = (
    re.compile(r"\bpf_(?:test|live)_[A-Za-z0-9_]{16,}"),  # PayFast-style API keys
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS access key id
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),  # GitHub tokens
    re.compile(r"\bATATT[A-Za-z0-9_\-=]{20,}"),  # Atlassian API tokens
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),  # OpenAI-style keys
    re.compile(r"\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}"),  # JWTs
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.+?-----END [A-Z ]*PRIVATE KEY-----", re.S),
)
_SENSITIVE_NAME = r"[A-Za-z0-9_]*(?:password|passwd|secret|token|api[_-]?key)[A-Za-z0-9_]*"
# password: 'value'  /  "apiKey" = "value"   (quoted values only: `password: user.password` is code)
_QUOTED = re.compile(rf"(?i)\b({_SENSITIVE_NAME})(['\"]?\s*[:=]\s*)(['\"])([^'\"\s]{{4,}})\3")
# PAYFAST_API_KEY=value   (env-file style, at the start of a line)
_ENV_LINE = re.compile(rf"(?im)^(\s*{_SENSITIVE_NAME})(=)()([^\s'\"]{{4,}})$")

_SECRET_FILE_NAMES = re.compile(r"^(\.env(\..*)?|id_[a-z0-9]+|credentials(\..*)?)$")
_SECRET_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".jks", ".keystore"})


def is_secret_file(path: str) -> bool:
    name = PurePosixPath(path).name.lower()
    return bool(_SECRET_FILE_NAMES.match(name)) or PurePosixPath(name).suffix in _SECRET_SUFFIXES


def redact(text: str) -> tuple[str, int]:
    """Return the redacted text and how many values were replaced (never the values)."""
    count = 0

    def _assignment(match: re.Match[str]) -> str:
        nonlocal count
        name, sep, quote, value = match.groups()
        if value in PUBLIC_DEMO_VALUES or value == REDACTED:
            return match.group(0)
        count += 1
        return f"{name}{sep}{quote}{REDACTED}{quote}"

    def _token(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return REDACTED

    for pattern in _TOKEN_PATTERNS:  # specific shapes first, then name=value assignments
        text = pattern.sub(_token, text)
    text = _QUOTED.sub(_assignment, text)
    text = _ENV_LINE.sub(_assignment, text)
    return text, count
