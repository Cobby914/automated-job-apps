"""Check dates and availability without inferring candidate commitments."""

from __future__ import annotations

import calendar
import re

from jobapps.graduation import GRADUATION_JUNE_2028
from jobapps.models import EligibilityAssessment, Job

_MONTHS = {
    name.casefold(): index
    for names in (calendar.month_name, calendar.month_abbr)
    for index, name in enumerate(names)
    if name
}
_MONTHS.update(winter=1, spring=3, summer=6, fall=9, autumn=9, sept=9)
_NAMED_MONTH = r"(?:" + "|".join(_MONTHS) + r")\.?\s+20\d{2}"
_START = re.compile(
    rf"\b(?:start(?:ing|s| date)?|begin(?:ning|s)?)\s*(?:(?:in|on)\s+|:\s*)?({_NAMED_MONTH}|20\d{{2}}-\d{{2}})\b",
    re.I,
)
_GRAD_ROLE = re.compile(r"\b(?:new[ -]grad(?:uate)?|graduate (?:engineer|program|role)|university grad)\b", re.I)
_DEGREE_BY_START = re.compile(
    r"\b(?:degree|graduat\w*)\b[^.!?\n]{0,55}\b(?:by|before|prior to) (?:the |your )?(?:start|employment)\b",
    re.I,
)
_COOP = re.compile(r"\bco[ -]?op\b", re.I)
_INTERN = re.compile(r"\bintern(?:ship)?\b", re.I)
_EXTENDED = re.compile(r"\b(?:1[3-9]|[2-9]\d)[ -]+weeks?\b|\b(?:[4-9]|1[0-2])[ -]+months?\b", re.I)
_RETURN = re.compile(
    r"\b(?:must|required to|expected to)\s+(?:be\s+)?return(?:ing)? to (?:school|university|college)\b", re.I,
)
_GRAD_WINDOW = re.compile(
    rf"\bgradua\w*(?:\s+\w+){{0,4}}\s+between\s+({_NAMED_MONTH})\s+and\s+({_NAMED_MONTH})\b",
    re.I,
)


def _month(value: str) -> tuple[int, int] | None:
    if match := re.fullmatch(r"(20\d{2})-(0[1-9]|1[0-2])", value.strip()):
        return int(match[1]), int(match[2])
    if match := re.fullmatch(r"([a-z]+)\.?\s+(20\d{2})", value.strip().casefold()):
        if match[1] in _MONTHS:
            return int(match[2]), _MONTHS[match[1]]
    return None


def assess_eligibility(job: Job) -> EligibilityAssessment:
    requirements = job.eligibility
    graduation = _month(GRADUATION_JUNE_2028)
    assert graduation is not None
    description_start = _START.search(job.description)
    title_date = re.search(rf"\b{_NAMED_MONTH}\b", job.title, re.I)
    start_text = job.starts
    if not start_text and description_start:
        start_text = description_start[1]
    if not start_text and title_date:
        start_text = title_date[0]
    start = _month(start_text)
    end = _month(requirements.ends)
    window = _GRAD_WINDOW.search(job.description)
    earliest_text = requirements.graduation_earliest or (window[1] if window else "")
    latest_text = requirements.graduation_latest or (window[2] if window else "")
    earliest, latest = _month(earliest_text), _month(latest_text)
    conflicts: list[str] = []
    review: list[str] = []

    for label, value, parsed in (
        ("start", start_text, start), ("end", requirements.ends, end),
        ("earliest graduation", earliest_text, earliest), ("latest graduation", latest_text, latest),
    ):
        if value and parsed is None:
            review.append(f"Confirm the {label} date ({value}).")

    if earliest and latest and earliest > latest:
        review.append("Confirm the graduation window, since its dates are reversed.")
    elif (earliest and graduation < earliest) or (latest and graduation > latest):
        conflicts.append(
            f"June 2028 falls outside the posting's graduation window ({earliest_text or 'open'} to {latest_text or 'open'})."
        )

    degree_by_start = requirements.degree_required_by_start or bool(_DEGREE_BY_START.search(job.description))
    if degree_by_start or _GRAD_ROLE.search(job.title):
        if start and start < graduation:
            if degree_by_start:
                conflicts.append(f"The role requires a degree by {start_text}. The degree is expected in June 2028.")
            else:
                review.append(
                    f"Confirm degree requirements for the graduate role starting {start_text}, before June 2028 graduation."
                )
        elif not start or start == graduation:
            review.append("Confirm whether the degree will be completed by the role's exact start date.")

    if start and end and end < start:
        review.append("Confirm the start and end dates, since they are reversed.")
    if requirements.return_to_school or _RETURN.search(job.description):
        if (end or start) and (end or start) > graduation:
            conflicts.append("The posting requires a return to school after the placement, which extends past June 2028.")
        elif end is None or end == graduation:
            review.append("Confirm the placement end date and whether you will return to school afterward.")

    placement = _COOP.search(job.title) or _INTERN.search(job.title)
    extended = start and end and (end[0] - start[0]) * 12 + end[1] - start[1] >= 4
    if requirements.availability_confirmed is False:
        conflicts.append("Candidate availability for the placement is marked unavailable.")
    elif requirements.availability_confirmed is None and (
        _COOP.search(job.title) or placement and (extended or _EXTENDED.search(job.description))
    ):
        review.append("Confirm availability for the full co-op or extended internship term.")

    if conflicts:
        return EligibilityAssessment(status="conflict", reasons=[*conflicts, *review])
    if review:
        return EligibilityAssessment(status="needs_review", reasons=review)
    return EligibilityAssessment()
