import os

# Read by deepeval at import time, so set them first.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")  # no usage telemetry
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "1800")  # slow local judge
# One judge call on a long context (KA-022, KA-031) took over the 600 s per-attempt limit.
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "1200")

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
from deepeval.models import DeepEvalBaseLLM  # noqa: E402

from evaluation.deepeval_config import build_judge  # noqa: E402
from evaluation.runner import EvalRun, latest_run, load_run  # noqa: E402

EVAL_DIR = Path(__file__).parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    # evaluation/ scores real answers with a real judge: opt back into the network.
    for item in items:
        if EVAL_DIR in item.path.parents:
            item.add_marker(pytest.mark.enable_socket)
            item.add_marker(pytest.mark.eval)


@pytest.fixture(scope="session")
def saved_run() -> EvalRun:
    """The run to score: EVAL_RUN=<path>, else the newest in reports/eval/. The agent run is
    slow (minutes per case on a laptop), so `python -m evaluation run` makes it once."""
    path = Path(os.environ["EVAL_RUN"]) if "EVAL_RUN" in os.environ else latest_run()
    if path is None:
        pytest.skip("no saved run: `uv run python -m evaluation run` first")
    return load_run(path)


@pytest.fixture(scope="session")
def judge() -> DeepEvalBaseLLM:
    return build_judge()
