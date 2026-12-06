"""Step 1: the isolation baseline holds for every deterministic test."""

import os
import socket
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

import ai_qe_core
import pytest
from pytest_socket import SocketBlockedError

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# pytest-socket warns on every blocked attempt; here the attempt is the point of the test.
@pytest.mark.filterwarnings("ignore:A test tried to use socket.socket:UserWarning")
def test_real_socket_is_blocked() -> None:
    with pytest.raises(SocketBlockedError):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)


def test_shell_credentials_are_not_visible() -> None:
    # Run with `ATLASSIAN_API_TOKEN=leak OPENAI_API_KEY=leak uv run pytest`.
    for name in ("ATLASSIAN_API_TOKEN", "OPENAI_API_KEY"):
        assert name not in os.environ, f"{name} leaked into a test"


def test_ai_qe_core_is_the_released_package() -> None:
    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = next(p for p in lock["package"] if p["name"] == "ai-qe-core")

    assert "registry" in locked["source"], "ai-qe-core must come from the registry, not a path"
    assert version("ai-qe-core") == locked["version"]

    installed_at = Path(ai_qe_core.__file__).resolve()
    assert installed_at.is_relative_to(Path(sys.prefix).resolve())
    assert "site-packages" in installed_at.parts
