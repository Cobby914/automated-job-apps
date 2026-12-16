"""Command-line entry points."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from jobapps.career import get_career_bank
from jobapps.config import DEFAULT_POLL_SECONDS, load_env
from jobapps.graduation import resolve_graduation_date
from jobapps.models import load_job
from jobapps.notion import create_database
from jobapps.pipeline import run_job_file
from jobapps.plan import build_application_plan
from jobapps.tracking import OUTCOMES, REJECTION_STAGES, record_outcome
from jobapps.watch import watch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate tailored resumes and cover letters from job files.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("watch", help="Watch jobs/ and generate when a YAML file is dropped")

    process = sub.add_parser("process", help="Process one job YAML file immediately")
    process.add_argument("job_file", type=Path)

    plan = sub.add_parser("plan", help="Preview role profile, evidence and eligibility locally")
    plan.add_argument("job_file", type=Path)

    outcome = sub.add_parser("record-outcome", help="Record an application outcome and submitted resume version")
    outcome.add_argument("output_dir", type=Path)
    outcome.add_argument("outcome", choices=OUTCOMES)
    outcome.add_argument("--stage", choices=REJECTION_STAGES, help="Stage of a rejection, if known")
    outcome.add_argument("--notes", default="")
    submitted = outcome.add_mutually_exclusive_group()
    submitted.add_argument("--resume", type=Path, help="Exact PDF that was submitted")
    submitted.add_argument("--generated-resume", action="store_true", help="Confirm the generated PDF was submitted")

    worker = sub.add_parser(
        "worker",
        help="Poll jobs/ with flock claiming (for Docker Compose replicas)",
    )
    worker.add_argument(
        "--poll",
        type=float,
        default=DEFAULT_POLL_SECONDS,
        help=f"Seconds between idle polls (default {DEFAULT_POLL_SECONDS})",
    )
    worker.add_argument(
        "--worker-id",
        default=None,
        help="Label for logs (default: WORKER_ID, HOSTNAME, or pid)",
    )

    sub.add_parser("setup-notion", help="Create the applications database on a shared Notion page")

    args = parser.parse_args(argv)
    load_env()

    if args.command == "plan":
        try:
            job = load_job(args.job_file.expanduser())
            resolve_graduation_date(job)
            result = build_application_plan(job, get_career_bank(), log_ranking=False)
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
        print(result.model_dump_json(indent=2))
        return 0
    if args.command == "record-outcome":
        directory = args.output_dir.expanduser()
        pdf = directory / "materials" / "resume.pdf" if args.generated_resume else args.resume
        try:
            path = record_outcome(
                directory, args.outcome, stage=args.stage,
                submitted_resume=pdf.expanduser() if pdf is not None else None, notes=args.notes,
            )
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
        print(f"Recorded {args.outcome} in {path.resolve()}")
        return 0
    if args.command == "watch":
        watch()
        return 0
    if args.command == "process":
        path = args.job_file.expanduser().resolve()
        if not path.is_file():
            print(f"Job file not found: {path}", file=sys.stderr)
            return 1
        try:
            result = run_job_file(path)
        except Exception as error:
            print(error, file=sys.stderr)
            return 1
        print(f"Wrote {result.output_dir}")
        if result.metrics.manual_review:
            print(f"Needs manual review. {result.metrics.manual_review_reason}", file=sys.stderr)
        elif not result.skipped_duplicate:
            print("Checker approved the generated materials.")
        return 0
    if args.command == "worker":
        if os.name == "nt":
            parser.error("worker requires Linux/Docker; use watch or process on Windows")
        from jobapps.worker import worker_loop

        worker_loop(poll_seconds=args.poll, worker_id=args.worker_id)
        return 0
    if args.command == "setup-notion":
        database_id = create_database()
        print("Created Notion database.")
        print(f"NOTION_DATABASE_ID={database_id}")
        print("This value was written to .env if that file exists.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
