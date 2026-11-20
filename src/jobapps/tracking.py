"""Track application outcomes against the PDF the candidate actually submitted."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

OUTCOMES = ("applied", "assessment", "interview", "offer", "rejected", "withdrawn")
REJECTION_STAGES = ("eligibility", "screening", "assessment", "interview", "offer", "unknown")


def resume_version(pdf: Path) -> str:
    with pdf.open("rb") as handle:
        if handle.read(5) != b"%PDF-":
            raise ValueError(f"Expected a resume PDF at {pdf}")
        handle.seek(0)
        return f"sha256:{hashlib.file_digest(handle, 'sha256').hexdigest()}"


def record_outcome(
    output_dir: Path,
    outcome: str,
    *,
    stage: str | None = None,
    submitted_resume: Path | None = None,
    notes: str = "",
) -> Path:
    if outcome not in OUTCOMES:
        raise ValueError(f"Unknown application outcome: {outcome}")
    if stage and (outcome != "rejected" or stage not in REJECTION_STAGES):
        raise ValueError("A rejection stage is only valid for a rejected application.")
    if not (output_dir / "inputs" / "job.yaml").is_file():
        raise ValueError(f"Expected an application output folder at {output_dir}")

    directory = output_dir / "meta" / "outcomes"
    submitted_version = resume_version(submitted_resume) if submitted_resume is not None else None
    if submitted_resume is None and outcome != "applied":
        for path in sorted(directory.glob("*.json"), reverse=True):
            previous = json.loads(path.read_text(encoding="utf-8"))
            if previous["outcome"] == "applied" or previous.get("submitted_resume_version"):
                submitted_version = previous.get("submitted_resume_version")
                break

    now = datetime.now(timezone.utc)
    record = {
        "recorded_at": now.isoformat(),
        "outcome": outcome,
        "rejection_stage": (stage or "unknown") if outcome == "rejected" else None,
        "submitted_resume_version": submitted_version,
        "notes": notes,
    }
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{now:%Y%m%dT%H%M%S%fZ}-{uuid4().hex}.json"
    handle = NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target
