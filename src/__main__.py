"""CLI entrypoint: ``python -m src run|init-db|leads`` (or console script leadflow)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from src.config import get_settings
from src.contracts import VerificationStatus
from src.exceptions import LeadFlowError
from src.logging_conf import setup_logging
from src.runtime import LeadFlowRuntime
from src.storage.repository import init_db


async def _cmd_run(limit: int, dry_run: bool) -> int:
    """Run the pipeline once and print the RunResult JSON."""
    settings = get_settings()
    runtime = LeadFlowRuntime(settings)
    try:
        await runtime.start()
        result = await runtime.orchestrator.run(limit=limit, dry_run=dry_run)
    finally:
        await runtime.close()
    # Result JSON goes to stdout; logs go to stderr.
    print(result.model_dump_json(indent=2))
    return 0 if not result.errors else 1


async def _cmd_init_db() -> int:
    settings = get_settings()
    runtime = LeadFlowRuntime(settings)
    try:
        await init_db(runtime.engine)
    finally:
        await runtime.engine.dispose()
    print("database initialized")
    return 0


async def _cmd_leads(args: argparse.Namespace) -> int:
    settings = get_settings()
    runtime = LeadFlowRuntime(settings)
    try:
        await init_db(runtime.engine)
        status = VerificationStatus(args.status) if args.status else None
        leads = await runtime.orchestrator.repo.list_recent(limit=args.limit, status=status)
    finally:
        await runtime.close()
    rows: list[dict[str, Any]] = [lead.model_dump(mode="json") for lead in leads]
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


def main() -> None:
    """Argument parsing and command dispatch."""
    parser = argparse.ArgumentParser(
        prog="leadflow", description="LeadFlow AI - automated B2B lead discovery"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Run the pipeline once")
    run.add_argument("--limit", type=int, default=None, help="candidates to process (1..100)")
    run.add_argument("--dry-run", action="store_true", help="no writes to DB/CRM")

    sub.add_parser("init-db", help="Create database tables")

    leads = sub.add_parser("leads", help="List recent leads as JSON")
    leads.add_argument("--limit", type=int, default=20)
    leads.add_argument("--status", choices=[s.value for s in VerificationStatus])

    args = parser.parse_args()
    settings = get_settings()
    setup_logging(settings.log_level)

    try:
        if args.cmd == "run":
            limit = args.limit if args.limit is not None else settings.pipeline_limit
            code = asyncio.run(_cmd_run(limit=limit, dry_run=args.dry_run))
        elif args.cmd == "init-db":
            code = asyncio.run(_cmd_init_db())
        else:
            code = asyncio.run(_cmd_leads(args))
    except LeadFlowError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2) from e
    raise SystemExit(code)


if __name__ == "__main__":
    main()
