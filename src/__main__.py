"""CLI entrypoint: ``python -m src run|init-db|leads`` (or console script leadflow)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.config import get_settings
from src.contracts import VerificationStatus
from src.crm.airtable_client import AirtableCRMClient
from src.exceptions import CRMError, LeadFlowError, StorageError
from src.logging_conf import setup_logging
from src.pipeline.factory import build_crm
from src.runtime import LeadFlowRuntime
from src.storage.repository import (
    SqlDomainAttemptStore,
    SqlLeadRepository,
    build_engine,
    init_db,
)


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


async def _cmd_redeliver_crm() -> int:
    """Re-deliver qualified leads to the CURRENT CRM backend (ADR-010).

    For a one-time migration after a backend switch (e.g. local JSONL
    -> Airtable): drops delivery markers written by the other backend,
    then pushes the pending qualified leads through the standard
    outbox path (reusing stored outreach drafts — no new LLM calls).
    """
    settings = get_settings()
    runtime = LeadFlowRuntime(settings)
    try:
        await runtime.start()
        if not settings.airtable_enabled:
            print(
                "warning: AIRTABLE_API_KEY / AIRTABLE_BASE_ID are not set; "
                "re-delivering to the local JSONL backend",
                file=sys.stderr,
            )
        reset = await runtime.orchestrator.repo.reset_legacy_crm_delivery()
        result = await runtime.orchestrator.redeliver_outbox()
    finally:
        await runtime.close()
    print(
        json.dumps(
            {"reset_legacy_markers": reset, "run": result.model_dump(mode="json")},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if not result.errors else 1


async def _cmd_reset_demo(wipe_crm: bool) -> int:
    """Clean local state (and optionally the CRM) for a repeatable demo run.

    Deletes every stored lead and every cooldown attempt, so discovery
    treats all domains as fresh and the next ``run`` repeats the full
    flow: find -> enrich -> qualify -> push. With ``--crm`` the Airtable
    Leads table is emptied too (otherwise re-pushed leads would pile up
    as duplicates). Run it BETWEEN pipeline runs, not during one.
    """
    settings = get_settings()
    if wipe_crm and not settings.airtable_enabled:
        print(
            "error: --crm needs AIRTABLE_API_KEY / AIRTABLE_BASE_ID to be set",
            file=sys.stderr,
        )
        return 2
    engine = build_engine(settings.database_url)
    deleted_crm = 0
    try:
        await init_db(engine)
        session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            engine, expire_on_commit=False
        )
        deleted_leads = await SqlLeadRepository(session_factory).delete_all()
        deleted_attempts = await SqlDomainAttemptStore(session_factory).delete_all()
        if wipe_crm:
            crm, _ = build_crm(settings)
            if isinstance(crm, AirtableCRMClient):
                deleted_crm = await crm.delete_all()
    except (StorageError, CRMError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        await engine.dispose()
    print(
        json.dumps(
            {
                "deleted_leads": deleted_leads,
                "deleted_attempts": deleted_attempts,
                "deleted_crm_records": deleted_crm,
                "next_step": "python -m src run",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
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

    sub.add_parser(
        "redeliver-crm",
        help="Re-deliver qualified leads to the current CRM (after a backend switch)",
    )

    reset = sub.add_parser(
        "reset-demo",
        help="Delete all leads and cooldown attempts (add --crm to also empty the "
        "Airtable Leads table) so the next run repeats from scratch",
    )
    reset.add_argument(
        "--crm",
        action="store_true",
        help="also delete every record in the Airtable Leads table",
    )

    args = parser.parse_args()
    settings = get_settings()
    setup_logging(settings.log_level)

    try:
        if args.cmd == "run":
            limit = args.limit if args.limit is not None else settings.pipeline_limit
            code = asyncio.run(_cmd_run(limit=limit, dry_run=args.dry_run))
        elif args.cmd == "init-db":
            code = asyncio.run(_cmd_init_db())
        elif args.cmd == "redeliver-crm":
            code = asyncio.run(_cmd_redeliver_crm())
        elif args.cmd == "reset-demo":
            code = asyncio.run(_cmd_reset_demo(wipe_crm=args.crm))
        else:
            code = asyncio.run(_cmd_leads(args))
    except LeadFlowError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2) from e
    raise SystemExit(code)


if __name__ == "__main__":
    main()
