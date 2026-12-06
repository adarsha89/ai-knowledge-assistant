"""Cross-encoder reranking (FR3, D4): reads query and chunk together, slower but sharper."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Local ONNX cross-encoder via fastembed. The model downloads once into `cache_dir`."""

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._model: TextCrossEncoder | None = None  # loaded on first use, not at import

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        if self._model is None:
            self._model = TextCrossEncoder(
                model_name=self._model_name, cache_dir=str(self._cache_dir)
            )
        return [float(s) for s in self._model.rerank(query, list(texts))]
