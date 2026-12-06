"""`uv run python -m app.mcp serve [--http]` and the human approval commands.

approvals list [--status pending]      approvals approve <id> --user <name>
approvals show <id>                    approvals reject <id> --user <name>
audit
"""

import argparse
import asyncio
import json
import sys

from app.config import Settings, get_settings
from app.domain.approvals import ApprovalStatus
from app.domain.errors import ServiceError
from app.mcp.auth import DemoTokenVerifier, fixed_caller, token_caller
from app.mcp.server import build_server
from app.mcp.wiring import approval_store, open_services


async def serve(settings: Settings, http: bool) -> None:
    async with open_services(settings) as services:
        if http:
            if not settings.demo_users:
                raise SystemExit("--http needs APP_DEMO_USERS (token → user + role) in .env")
            server = build_server(
                services,
                token_caller,
                token_verifier=DemoTokenVerifier(settings.demo_users),
                host=settings.mcp_host,
                port=settings.mcp_port,
            )
            await server.run_streamable_http_async()
        else:  # stdout belongs to the protocol: never print() in this branch
            server = build_server(services, fixed_caller(settings.mcp_user, settings.mcp_role))
            await server.run_stdio_async()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    serve_cmd = sub.add_parser("serve")
    serve_cmd.add_argument("--http", action="store_true", help="Streamable HTTP + demo tokens")
    approvals = sub.add_parser("approvals").add_subparsers(dest="action", required=True)
    listing = approvals.add_parser("list")
    listing.add_argument("--status", type=ApprovalStatus, choices=list(ApprovalStatus))
    approvals.add_parser("show").add_argument("id")
    for name in ("approve", "reject"):
        decide = approvals.add_parser(name)
        decide.add_argument("id")
        decide.add_argument("--user", required=True)
    sub.add_parser("audit")
    args = parser.parse_args()

    settings = get_settings()
    if args.command == "serve":
        asyncio.run(serve(settings, args.http))
        return
    store = approval_store(settings)
    try:
        if args.command == "audit":
            for event in store.audit_log():
                print(
                    f"{event.at:%Y-%m-%d %H:%M:%S}  {event.event:15} {event.user:12} "
                    f"{event.approval_id or '-'}  {event.detail}"
                )
        elif args.action == "list":
            for a in store.list(args.status):
                print(
                    f"{a.id}  {a.status:9} {a.requested_by:12} {a.action}  "
                    f"{len(a.payload)} item(s), expires {a.expires_at:%H:%M}"
                )
        elif args.action == "show":
            print(json.dumps(store.get(args.id).model_dump(mode="json"), indent=2))
        else:
            decided = store.decide(args.id, args.user, approve=args.action == "approve")
            print(f"{decided.id} {decided.status}")
    except ServiceError as error:
        print(f"{error.code}: {error.message}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
