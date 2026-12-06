"""`uv run python -m app.retrieval search "query"` or `... compare` (golden set, all strategies)."""

import argparse
from pathlib import Path

from app.config import PROJECT_ROOT, get_settings
from app.domain.corpus import Module
from app.domain.permissions import Role
from app.ingestion.metadata import SourceType
from app.retrieval.evaluation import evaluate, load_golden
from app.retrieval.filters import SearchFilters
from app.retrieval.hybrid import Strategy
from app.retrieval.service import build_retriever

GOLDEN = PROJECT_ROOT / "evaluation" / "retrieval_golden.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    search = sub.add_parser("search")
    search.add_argument("query")
    search.add_argument("--role", type=Role, choices=list(Role), default=Role.QA)
    search.add_argument("--source-type", type=SourceType, choices=list(SourceType), action="append")
    search.add_argument("--module", type=Module, choices=list(Module), action="append")
    search.add_argument(
        "--strategy", type=Strategy, choices=list(Strategy), default=Strategy.HYBRID_RERANK
    )
    search.add_argument("-k", type=int, default=5)
    compare = sub.add_parser("compare")
    compare.add_argument("--golden", type=Path, default=GOLDEN)
    compare.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    retriever = build_retriever(get_settings())
    if args.command == "search":
        filters = SearchFilters(
            source_types=frozenset(args.source_type or ()), modules=frozenset(args.module or ())
        )
        result = retriever.search(
            args.query, role=args.role, filters=filters, k=args.k, strategy=args.strategy
        )
        print(f"strategy={result.strategy} reranked={result.reranked}")
        for c in result.chunks:
            ranks = f"v={c.vector_rank} b={c.keyword_rank}"
            print(f"{c.score:8.4f}  {ranks:12}  {c.metadata['source_type']:10} {c.source_id}")
        return

    golden = load_golden(args.golden)
    print(f"{len(golden)} queries, k={args.k}")
    row = "{:14} {:>8} {:>8} {:>6} {:>6} {:>8}"
    print(row.format("strategy", "hit@k", "recall", "MRR", "leaks", "seconds"))
    for strategy in Strategy:
        r = evaluate(retriever, golden, strategy, args.k)
        print(
            row.format(
                strategy,
                f"{r.hit_rate:.2f}",
                f"{r.recall:.2f}",
                f"{r.mrr:.2f}",
                r.leaks,
                f"{r.seconds:.1f}",
            )
        )


if __name__ == "__main__":
    main()
