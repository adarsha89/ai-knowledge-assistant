"""The judge for LLM metrics: local Ollama by default, free, nothing leaves the machine."""

import os

from deepeval.models import OllamaModel

from app.config import get_settings

# A different model family than the agent (qwen2.5:14b) limits self-preference bias.
JUDGE_MODEL = os.environ.get("EVAL_JUDGE_MODEL", "mistral-small:22b")


def build_judge() -> OllamaModel:
    return OllamaModel(model=JUDGE_MODEL, base_url=get_settings().ollama_base_url, temperature=0)
