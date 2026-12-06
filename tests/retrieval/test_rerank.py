from pathlib import Path

from pytest_mock import MockerFixture

from app.retrieval.rerank import CrossEncoderReranker


def test_loads_the_model_once_lazily_and_returns_floats(
    mocker: MockerFixture, tmp_path: Path
) -> None:
    model_cls = mocker.patch("app.retrieval.rerank.TextCrossEncoder", autospec=True)
    model_cls.return_value.rerank.return_value = iter([0.25, -1.5])
    reranker = CrossEncoderReranker("some/model", tmp_path)
    model_cls.assert_not_called()  # nothing downloads at construction

    assert reranker.score("q", ["a", "b"]) == [0.25, -1.5]
    model_cls.return_value.rerank.return_value = iter([1.0])
    reranker.score("q", ["c"])
    model_cls.assert_called_once_with(model_name="some/model", cache_dir=str(tmp_path))


def test_no_texts_means_no_model(mocker: MockerFixture, tmp_path: Path) -> None:
    model_cls = mocker.patch("app.retrieval.rerank.TextCrossEncoder", autospec=True)
    assert CrossEncoderReranker("m", tmp_path).score("q", []) == []
    model_cls.assert_not_called()
