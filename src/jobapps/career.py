"""Load and cache the structured career bank."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from jobapps.config import CAREER_DIR
from jobapps.models import (
    Contact,
    Education,
    RoleProfile,
    SkillGroup,
    allowed_skill_names,
    numeric_claim_tokens,
    numeric_percent_flags,
    parse_skills_bank,
)

MetricKind = Literal["absolute", "relative", "count"]
SectionKind = Literal["experience", "research"]


class Fact(BaseModel):
    id: str
    text: str


class Metric(BaseModel):
    id: str
    text: str
    kind: MetricKind

    @field_validator("kind", mode="before")
    @classmethod
    def normalize_kind(cls, value: object) -> str:
        key = str(value or "").strip().casefold()
        if key not in {"absolute", "relative", "count"}:
            raise ValueError(
                f"metric kind must be absolute, relative, or count; got {value!r}"
            )
        return key


def metric_kind_issues(bullet_text: str, metrics: list[Metric]) -> list[str]:
    """Reject restating a relative metric as absolute (or the reverse)."""
    bullet_pct = numeric_percent_flags(bullet_text)
    issues: list[str] = []
    for metric in metrics:
        metric_pct = numeric_percent_flags(metric.text)
        for number, is_pct in metric_pct.items():
            if number not in bullet_pct:
                continue
            restated_pct = bullet_pct[number]
            if is_pct == restated_pct:
                continue
            if metric.kind == "relative" and is_pct and not restated_pct:
                issues.append(f"relative metric {metric.id} restated without a percent")
            elif metric.kind == "relative" and not is_pct and restated_pct:
                issues.append(f"relative metric {metric.id} restated as a percentage")
            elif metric.kind in {"absolute", "count"} and not is_pct and restated_pct:
                issues.append(f"{metric.kind} metric {metric.id} restated as a percentage")
            elif metric.kind in {"absolute", "count"} and is_pct and not restated_pct:
                issues.append(
                    f"{metric.kind} metric {metric.id} restated without a percent"
                )
    return issues


class CanonicalBullet(BaseModel):
    id: str
    text: str
    sources: list[str] = Field(default_factory=list)
    alternative_group: str = Field(default="", exclude=True)


class ExperienceRecord(BaseModel):
    id: str
    company: str
    role: str
    location: str = ""
    start: str = ""
    end: str = ""
    section: SectionKind = "experience"
    summary: str = ""
    claim_limits: list[str] = Field(default_factory=list)
    lead_bullet: str = ""

    @field_validator("section", mode="before")
    @classmethod
    def normalize_section(cls, value: object) -> str:
        key = str(value or "experience").strip().casefold()
        if key not in {"experience", "research"}:
            raise ValueError(f"section must be experience or research; got {value!r}")
        return key
    technologies: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)
    metrics: list[Metric] = Field(default_factory=list)
    bullets: list[CanonicalBullet] = Field(default_factory=list)
    tracks: list[str] = Field(default_factory=list)

    def source_ids(self) -> set[str]:
        ids = {self.id}
        ids.update(item.id for item in self.facts)
        ids.update(item.id for item in self.metrics)
        ids.update(item.id for item in self.bullets)
        return ids

    def fact_metric_ids(self) -> set[str]:
        return {item.id for item in self.facts} | {item.id for item in self.metrics}

    def prompt_payload(self) -> dict[str, object]:
        return {
            "id": self.id,
            "company": self.company,
            "role": self.role,
            "location": self.location,
            "start": self.start,
            "end": self.end,
            "section": self.section,
            "summary": self.summary,
            "claim_limits": self.claim_limits,
            "technologies": self.technologies,
            "facts": [item.model_dump() for item in self.facts],
            "metrics": [item.model_dump() for item in self.metrics],
            "bullets": [item.model_dump() for item in self.bullets],
        }


class ProjectRecord(BaseModel):
    id: str
    name: str
    url: str = ""
    start: str = ""
    end: str = ""
    summary: str = ""
    claim_limits: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)
    metrics: list[Metric] = Field(default_factory=list)
    bullets: list[CanonicalBullet] = Field(default_factory=list)
    stack: str = ""
    tracks: list[str] = Field(default_factory=list)

    def source_ids(self) -> set[str]:
        ids = {self.id}
        ids.update(item.id for item in self.facts)
        ids.update(item.id for item in self.metrics)
        ids.update(item.id for item in self.bullets)
        return ids

    def fact_metric_ids(self) -> set[str]:
        return {item.id for item in self.facts} | {item.id for item in self.metrics}

    def content_bullets(self) -> list[CanonicalBullet]:
        return [item for item in self.bullets if not item.text.strip().lower().startswith("stack:")]

    def prompt_payload(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "url": self.url,
            "start": self.start,
            "end": self.end,
            "summary": self.summary,
            "claim_limits": self.claim_limits,
            "technologies": self.technologies,
            "stack": self.stack,
            "facts": [item.model_dump() for item in self.facts],
            "metrics": [item.model_dump() for item in self.metrics],
            "bullets": [item.model_dump() for item in self.bullets],
        }


class CourseRecord(BaseModel):
    id: str
    code: str = ""
    name: str
    tracks: list[str] = Field(default_factory=list)


class CareerProfile(BaseModel):
    contact: Contact
    education: list[Education] = Field(default_factory=list)
    awards: list[str] = Field(default_factory=list)


class SkillsInventory(BaseModel):
    categories: dict[str, list[str]] = Field(default_factory=dict)
    recommended: list[SkillGroup] = Field(default_factory=list)
    profile_defaults: dict[RoleProfile, list[str]] = Field(default_factory=dict)

    def allowed_names(self) -> set[str]:
        lines = []
        for heading, items in self.categories.items():
            lines.append(f"## {heading}")
            lines.extend(f"- {item}" for item in items)
        if self.recommended:
            lines.append("## Recommended General-Purpose Skills Section")
            for group in self.recommended:
                lines.append(f"**{group.category}:** {group.items}")
        return allowed_skill_names("\n".join(lines))

    def all_skill_items(self) -> list[tuple[str, str]]:
        """Return (category, item) pairs from inventory categories."""
        pairs: list[tuple[str, str]] = []
        for category, items in self.categories.items():
            for item in items:
                pairs.append((category, item))
        return pairs


class CareerBank(BaseModel):
    profile: CareerProfile
    experiences: list[ExperienceRecord] = Field(default_factory=list)
    projects: list[ProjectRecord] = Field(default_factory=list)
    courses: list[CourseRecord] = Field(default_factory=list)
    skills: SkillsInventory = Field(default_factory=SkillsInventory)

    def experience_by_id(self) -> dict[str, ExperienceRecord]:
        return {item.id: item for item in self.experiences}

    def work_experiences(self) -> list[ExperienceRecord]:
        return [item for item in self.experiences if item.section != "research"]

    def research_experiences(self) -> list[ExperienceRecord]:
        return [item for item in self.experiences if item.section == "research"]

    def project_by_id(self) -> dict[str, ProjectRecord]:
        return {item.id: item for item in self.projects}

    def record_by_id(self, record_id: str) -> ExperienceRecord | ProjectRecord:
        exp = self.experience_by_id().get(record_id)
        if exp is not None:
            return exp
        project = self.project_by_id().get(record_id)
        if project is not None:
            return project
        raise KeyError(f"Unknown career record id: {record_id}")


def _read_yaml(path: Path) -> object:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_skills_inventory(path: Path) -> SkillsInventory:
    data = _read_yaml(path)
    if not isinstance(data, dict):
        raise ValueError(f"Skills file must be a YAML mapping: {path}")
    categories = data.get("categories") or {}
    if not isinstance(categories, dict):
        raise ValueError(f"Skills categories must be a mapping: {path}")
    recommended_raw = data.get("recommended") or []
    recommended = [SkillGroup.model_validate(item) for item in recommended_raw]
    parsed: dict[str, list[str]] = {}
    for heading, items in categories.items():
        parsed[str(heading)] = [str(item) for item in items or []]
    return SkillsInventory(
        categories=parsed,
        recommended=recommended,
        profile_defaults=data.get("profile_defaults", {}),
    )


def _validate_unique_ids(bank: CareerBank) -> None:
    seen: set[str] = set()
    duplicates: list[str] = []
    for record in [*bank.experiences, *bank.projects]:
        for source_id in sorted(record.source_ids()):
            if source_id in seen:
                duplicates.append(source_id)
            seen.add(source_id)
    if duplicates:
        raise ValueError("Duplicate career source ids: " + ", ".join(duplicates[:10]))


def _validate_canonical_sources(bank: CareerBank) -> None:
    errors: list[str] = []
    for record in bank.experiences:
        if record.lead_bullet and not any(
            bullet.id == record.lead_bullet and bullet.sources
            and not bullet.text.strip().lower().startswith("stack:")
            for bullet in record.bullets
        ):
            errors.append(f"{record.id} lead_bullet must name a sourced content bullet on that record")
    for record in [*bank.experiences, *bank.projects]:
        known = record.fact_metric_ids()
        for bullet in record.bullets:
            if bullet.text.strip().lower().startswith("stack:"):
                continue
            if not bullet.sources:
                errors.append(f"{bullet.id} has no sources")
                continue
            unknown = [source_id for source_id in bullet.sources if source_id not in known]
            if unknown:
                errors.extend(
                    f"{bullet.id} cites unknown source {source_id}" for source_id in unknown
                )
                continue
            claims = numeric_claim_tokens(bullet.text)
            if not claims:
                continue
            cited_metrics = [item for item in record.metrics if item.id in set(bullet.sources)]
            if not cited_metrics:
                errors.append(f"{bullet.id} has numeric claims but cites no metric sources")
                continue
            metric_nums: set[str] = set()
            for item in cited_metrics:
                metric_nums.update(numeric_claim_tokens(item.text))
            missing = [claim for claim in claims if claim not in metric_nums]
            if missing:
                errors.append(
                    f"{bullet.id} numeric claims "
                    + ", ".join(missing)
                    + " are not supported by cited metrics"
                )
                continue
            errors.extend(
                f"{bullet.id} {issue}"
                for issue in metric_kind_issues(bullet.text, cited_metrics)
            )
    if errors:
        raise ValueError("Career bank source errors: " + "; ".join(errors[:12]))


def load_career_bank(directory: Path | None = None) -> CareerBank:
    root = directory or CAREER_DIR
    profile_data = _read_yaml(root / "profile.yaml")
    if not isinstance(profile_data, dict):
        raise ValueError(f"Career profile must be a YAML mapping: {root / 'profile.yaml'}")
    skills_data = profile_data.get("skills")
    if isinstance(skills_data, dict):
        profile_data = dict(profile_data)
        profile_data["skills"] = [
            {"category": key, "items": value} for key, value in skills_data.items()
        ]
    profile = CareerProfile.model_validate(profile_data)

    experiences_raw = _read_yaml(root / "experiences.yaml")
    if not isinstance(experiences_raw, list):
        raise ValueError(f"Experiences file must be a YAML list: {root / 'experiences.yaml'}")
    projects_raw = _read_yaml(root / "projects.yaml")
    if not isinstance(projects_raw, list):
        raise ValueError(f"Projects file must be a YAML list: {root / 'projects.yaml'}")

    courses_path = root / "courses.yaml"
    courses_raw = _read_yaml(courses_path) if courses_path.is_file() else []
    if courses_raw is None:
        courses_raw = []
    if not isinstance(courses_raw, list):
        raise ValueError(f"Courses file must be a YAML list: {courses_path}")

    bank = CareerBank(
        profile=profile,
        experiences=[ExperienceRecord.model_validate(item) for item in experiences_raw],
        projects=[ProjectRecord.model_validate(item) for item in projects_raw],
        courses=[CourseRecord.model_validate(item) for item in courses_raw],
        skills=load_skills_inventory(root / "skills.yaml"),
    )
    _validate_unique_ids(bank)
    _validate_canonical_sources(bank)
    return bank


@lru_cache(maxsize=1)
def get_career_bank() -> CareerBank:
    """Process-level cache: parse career YAML once per worker."""
    return load_career_bank()


def skills_bank_markdown(skills: SkillsInventory) -> str:
    """Render inventory as markdown so existing skill helpers can reuse it."""
    lines: list[str] = []
    for heading, items in skills.categories.items():
        lines.append(f"## {heading}")
        lines.append("")
        for item in items:
            lines.append(f"- {item}")
        lines.append("")
    if skills.recommended:
        lines.append("## Recommended General-Purpose Skills Section")
        lines.append("")
        for group in skills.recommended:
            lines.append(f"**{group.category}:** {group.items}")
    return "\n".join(lines).strip() + "\n"


def skills_as_parseable_text(skills: SkillsInventory) -> str:
    return skills_bank_markdown(skills)


def parse_inventory_as_bank(skills: SkillsInventory) -> tuple[dict[str, list[str]], list[SkillGroup]]:
    return parse_skills_bank(skills_bank_markdown(skills))
