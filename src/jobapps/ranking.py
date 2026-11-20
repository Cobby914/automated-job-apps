"""Deterministic template scoring, experience/project ranking, and skill matching."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime

from jobapps.career import (
    CareerBank,
    CourseRecord,
    ExperienceRecord,
    ProjectRecord,
    SkillsInventory,
)
from jobapps.config import RANKING_LOG_PATH
from jobapps.models import (
    AUTO_TEMPLATE_ALIASES,
    RESUME_TEMPLATE_NAMES,
    Job,
    RoleProfile,
    SkillGroup,
    split_skill_items,
)
from jobapps.profiles import ROLE_FOCI

_TOKEN_RE = re.compile(r"[a-z0-9+#]+")

SWE_KEYWORDS = frozenset(
    {
        "backend",
        "frontend",
        "fullstack",
        "full-stack",
        "api",
        "apis",
        "database",
        "databases",
        "sql",
        "cloud",
        "web",
        "devops",
        "sre",
        "security",
        "platform",
        "infrastructure",
        "microservices",
        "distributed",
        "react",
        "node",
        "typescript",
        "javascript",
        "postgresql",
        "rest",
        "graphql",
        "shipping",
        "production",
        "software",
        "engineer",
        "services",
        "product",
    }
)

AI_KEYWORDS = frozenset(
    {
        "ml",
        "ai",
        "pytorch",
        "tensorflow",
        "robotics",
        "autonomy",
        "autonomous",
        "perception",
        "research",
        "neural",
        "nlp",
        "llm",
        "vision",
        "radar",
        "camera",
        "multimodal",
        "carla",
        "simulation",
        "sensor",
        "pointnet",
        "gnn",
        "reinforcement",
        "ppo",
        "dataset",
        "inference",
        "training",
    }
)

AI_PHRASES = (
    "machine learning",
    "deep learning",
    "computer vision",
    "artificial intelligence",
    "data science",
    "sensor fusion",
    "autonomous driving",
    "reinforcement learning",
)

SWE_PHRASES = (
    "software engineer",
    "full stack",
    "full-stack",
    "rest api",
    "web application",
    "backend engineer",
    "frontend engineer",
    "distributed systems",
)

_SCORE_MARGIN = 2
MIN_ABSOLUTE_SCORE = 4.0
MIN_SCORE_RATIO = 0.35
MAX_SKILLS_PER_GROUP = 5
MAX_COURSES = 6

# Prefer advanced / role-specific courses when a track has many matches.
_COURSE_PRIORITY = {
    "swe": [
        "compsci-161",
        "ics-46",
        "informatics-43",
        "ics-53",
        "ics-51",
        "ics-45c",
        "ics-6d",
        "ics-6b",
        "compsci-147",
        "ics-33",
        "ics-32a",
    ],
    "ai": [
        "compsci-175",
        "compsci-178",
        "compsci-171",
        "compsci-116",
        "compsci-179",
        "compsci-189",
        "compsci-183",
        "compsci-184a",
        "compsci-161",
        "ics-46",
        "stats-67",
        "math-3a",
    ],
    "default": [
        "compsci-178",
        "compsci-189",
        "compsci-179",
        "compsci-161",
        "ics-46",
        "stats-67",
        "compsci-183",
        "math-3a",
        "ics-53",
        "informatics-43",
        "ics-32a",
    ],
}

_CATEGORY_ALIASES = {
    "backend & apis": "Backend/Data",
    "databases & data": "Backend/Data",
    "frontend": "Frontend",
    "ai / machine learning": "AI/ML",
    "autonomy & simulation": "AI/ML",
    "systems & embedded": "Systems/Tools",
    "cloud & devops": "Systems/Tools",
    "developer tools": "Systems/Tools",
    "languages": "Languages",
}


def tokenize(text: str) -> set[str]:
    lowered = (text or "").casefold().replace("c++", "cplusplus").replace("c#", "csharp")
    return set(_TOKEN_RE.findall(lowered))


def job_text(job: Job) -> str:
    return "\n".join(part for part in (job.title, job.description, job.notes) if part)


def _keyword_hit(word: str, tokens: set[str], blob: str) -> bool:
    """Unigrams match tokens only; hyphenated terms may match the raw blob."""
    if "-" in word or " " in word:
        return word in blob
    return word in tokens


def score_template(job: Job) -> tuple[str, str, dict[str, int]]:
    """Return (template, reason, raw scores) from keyword overlap."""
    blob = job_text(job).casefold()
    tokens = tokenize(blob)
    swe = sum(1 for word in SWE_KEYWORDS if _keyword_hit(word, tokens, blob))
    ai = sum(1 for word in AI_KEYWORDS if _keyword_hit(word, tokens, blob))
    swe += sum(2 for phrase in SWE_PHRASES if phrase in blob)
    ai += sum(2 for phrase in AI_PHRASES if phrase in blob)
    scores = {"swe": swe, "ai": ai}
    if ai >= swe + _SCORE_MARGIN:
        return "ai", f"AI keywords outscored SWE ({ai} vs {swe}).", scores
    if swe >= ai + _SCORE_MARGIN:
        return "swe", f"SWE keywords outscored AI ({swe} vs {ai}).", scores
    return "default", f"SWE and AI scores were close ({swe} vs {ai}).", scores


def select_template(job: Job) -> tuple[str, str, bool]:
    """Honor an explicit YAML override; otherwise score the job description."""
    key = job.template.strip().lower()
    if key not in AUTO_TEMPLATE_ALIASES:
        if key not in RESUME_TEMPLATE_NAMES:
            allowed = ", ".join(sorted(RESUME_TEMPLATE_NAMES | AUTO_TEMPLATE_ALIASES))
            raise ValueError(f"Unknown template {job.template!r}; use auto or one of: {allowed}.")
        return key, "Set explicitly in job YAML.", False
    template, reason, _scores = score_template(job)
    return template, reason, True


@dataclass(frozen=True)
class RankedItem:
    record_id: str
    score: float
    kind: str  # "experience" or "project"
    explanation: str = ""
    matched_terms: tuple[str, ...] = ()


def _record_corpus(record: ExperienceRecord | ProjectRecord) -> str:
    parts = [
        " ".join(record.technologies),
        " ".join(record.tags),
        " ".join(record.domains),
        record.summary,
    ]
    if isinstance(record, ExperienceRecord):
        parts.extend([record.company, record.role])
    else:
        parts.append(record.name)
        parts.extend(record.stack.split(","))
    return " ".join(parts)


def _tech_hit(tech: str, job_tokens: set[str], blob: str) -> bool:
    """Match a technology name with tokens/phrases, never bare substrings."""
    name = tech.strip()
    if not name:
        return False
    tech_tokens = tokenize(name)
    if not tech_tokens:
        return False
    if len(tech_tokens) == 1:
        return next(iter(tech_tokens)) in job_tokens
    return name.casefold() in blob or tech_tokens <= job_tokens


def score_record_detailed(
    job: Job, record: ExperienceRecord | ProjectRecord, template: str,
    role_profile: RoleProfile = "general",
) -> RankedItem:
    hay = _record_corpus(record).casefold()
    blob = job_text(job).casefold()
    job_tokens = tokenize(blob)
    record_tokens = tokenize(hay)
    overlap = len(job_tokens & record_tokens)
    matched: list[str] = []
    tech_hits = 0
    for tech in record.technologies:
        if _tech_hit(tech, job_tokens, blob):
            tech_hits += 2
            matched.append(tech)
    tag_hits = 0
    for tag in record.tags:
        if tag.casefold().replace("-", " ") in blob:
            tag_hits += 1
            matched.append(tag)
    domain_hits = 0
    for domain in record.domains:
        if domain.casefold().replace("-", " ") in blob:
            domain_hits += 1
            matched.append(domain)
    track_bonus = 3.0 if template in {track.casefold() for track in record.tracks} else 0.0
    evidence = ROLE_FOCI[role_profile].evidence
    evidence_bonus = max(6, 22 - 3 * evidence.index(record.id)) if record.id in evidence else 0
    score = float(overlap + tech_hits + tag_hits + domain_hits + track_bonus + evidence_bonus)
    kind = "experience" if isinstance(record, ExperienceRecord) else "project"
    if matched:
        explanation = f"{record.id}: matched {', '.join(matched)}"
    else:
        explanation = f"{record.id}: token overlap {overlap}"
    if evidence_bonus:
        explanation += f". Verified evidence for the {role_profile} profile."
    return RankedItem(
        record_id=record.id,
        score=score,
        kind=kind,
        explanation=explanation,
        matched_terms=tuple(matched),
    )


def score_record(job: Job, record: ExperienceRecord | ProjectRecord, template: str) -> float:
    return score_record_detailed(job, record, template).score


def rank_experiences(job: Job, bank: CareerBank, template: str, role_profile: RoleProfile = "general") -> list[RankedItem]:
    ranked = [
        score_record_detailed(job, record, template, role_profile) for record in bank.work_experiences()
    ]
    ranked.sort(key=lambda item: (-item.score, item.record_id))
    return ranked


def rank_projects(job: Job, bank: CareerBank, template: str, role_profile: RoleProfile = "general") -> list[RankedItem]:
    ranked = [score_record_detailed(job, record, template, role_profile) for record in bank.projects]
    ranked.sort(key=lambda item: (-item.score, item.record_id))
    return ranked


def select_ranked(
    ranked: list[RankedItem],
    *,
    min_count: int,
    max_count: int,
    min_absolute: float = MIN_ABSOLUTE_SCORE,
    min_ratio: float = MIN_SCORE_RATIO,
) -> list[RankedItem]:
    """Keep high-scoring items up to max_count; pad to min_count if needed."""
    if not ranked:
        return []
    floor = max(min_absolute, ranked[0].score * min_ratio)
    selected = [item for item in ranked if item.score >= floor][:max_count]
    have = {item.record_id for item in selected}
    for item in ranked:
        if len(selected) >= min_count:
            break
        if item.record_id not in have:
            selected.append(item)
            have.add(item.record_id)
    return selected[:max_count]


def _normalize_skill(name: str) -> str:
    return " ".join(name.strip().split()).casefold()


def _compact_category(heading: str) -> str:
    key = heading.strip().casefold()
    return _CATEGORY_ALIASES.get(key, heading.strip())


def select_courses(
    courses: list[CourseRecord],
    template: str,
    *,
    max_count: int = MAX_COURSES,
) -> list[str]:
    """Pick resume-friendly course names for the selected track."""
    track = template.strip().casefold() or "default"
    priority = _COURSE_PRIORITY.get(track, _COURSE_PRIORITY["default"])
    priority_rank = {course_id: index for index, course_id in enumerate(priority)}
    eligible = [
        course
        for course in courses
        if not course.tracks or track in {item.casefold() for item in course.tracks}
    ]
    eligible.sort(
        key=lambda course: (
            priority_rank.get(course.id, len(priority)),
            course.name.casefold(),
        )
    )
    names: list[str] = []
    seen: set[str] = set()
    for course in eligible:
        key = course.name.strip().casefold()
        if not key or key in seen:
            continue
        names.append(course.name.strip())
        seen.add(key)
        if len(names) >= max_count:
            break
    return names


def select_skills(job: Job, skills: SkillsInventory, template: str) -> list[SkillGroup]:
    """Whitelist skill names from the job description; never invent."""
    blob = job_text(job)
    blob_cf = blob.casefold()
    inventory = skills.all_skill_items()
    # Longest names first so "GitHub Actions" wins over "Git".
    inventory.sort(key=lambda pair: len(pair[1]), reverse=True)
    matched: dict[str, list[str]] = {}
    used: set[str] = set()
    for category, item in inventory:
        key = _normalize_skill(item)
        if key in used:
            continue
        pattern = re.compile(r"(?<![a-z0-9])" + re.escape(item.casefold()) + r"(?![a-z0-9])")
        if pattern.search(blob_cf):
            compact = _compact_category(category)
            matched.setdefault(compact, [])
            if item not in matched[compact]:
                matched[compact].append(item)
            used.add(key)

    groups: list[SkillGroup] = []
    recommended = list(skills.recommended)
    if template == "ai":
        recommended.sort(key=lambda g: 0 if "ai" in g.category.casefold() else 1)
    elif template == "swe":
        recommended.sort(key=lambda g: 0 if "backend" in g.category.casefold() else 1)

    seed_categories = [group.category for group in recommended]
    for extra in matched:
        if extra not in seed_categories:
            seed_categories.append(extra)

    for category in seed_categories:
        default = next((g for g in recommended if g.category == category), None)
        names: list[str] = []
        if category in matched:
            names.extend(matched[category])
        if default:
            for item in split_skill_items(default.items):
                if _normalize_skill(item) not in {_normalize_skill(n) for n in names}:
                    names.append(item)
        if not names:
            continue
        # Skip one-item leftover groups; they add clutter for little signal.
        if len(names) < 2 and category not in {g.category for g in recommended[:3]}:
            continue
        groups.append(
            SkillGroup(
                category=category,
                items=", ".join(names[:MAX_SKILLS_PER_GROUP]),
            )
        )
        if len(groups) >= 5:
            break

    if len(groups) < 3:
        for group in recommended:
            if all(g.category != group.category for g in groups):
                names = split_skill_items(group.items)[:MAX_SKILLS_PER_GROUP]
                if len(names) < 2:
                    continue
                groups.append(SkillGroup(category=group.category, items=", ".join(names)))
            if len(groups) >= 3:
                break

    # Prefer fuller groups; drop singleton lines unless needed for the minimum.
    full = [group for group in groups if len(split_skill_items(group.items)) >= 2]
    thin = [group for group in groups if len(split_skill_items(group.items)) < 2]
    compacted = full + thin
    if len(full) >= 3:
        compacted = full
    return compacted[:5]


def select_profile_skills(
    job: Job,
    skills: SkillsInventory,
    role_profile: RoleProfile,
    records: list[ExperienceRecord | ProjectRecord],
    *,
    max_groups: int,
) -> list[SkillGroup]:
    """Use selected records as evidence and prioritize skills relevant to the role."""
    focus = ROLE_FOCI[role_profile]
    blob = job_text(job).casefold()
    job_tokens = tokenize(blob)
    candidates: dict[str, list[tuple[int, str]]] = {}
    evidence: dict[str, int] = {}
    for record in records:
        for tech in record.technologies:
            key = _normalize_skill(tech)
            if key in {"linux", "unix"}:
                key = "linux/unix"
            evidence.setdefault(key, len(evidence))
    for heading, skill in skills.all_skill_items():
        key = _normalize_skill(skill)
        if key not in evidence:
            continue
        category = _compact_category(heading)
        if heading == "Autonomy & Simulation" or skill == "SUMO":
            category = "Simulation"
        if skill == "pandas":
            category = "Backend/Data"
        if skill == "POSIX":
            category = "Systems/Tools"
        if skill in {"Grad-CAM", "PointNet", "RadarGNN", "TensorBoard"}:
            category = "AI/ML"
        priority = evidence[key] - (len(evidence) if _tech_hit(skill, job_tokens, blob) else 0)
        candidates.setdefault(category, []).append((priority, skill))

    categories = dict.fromkeys((*focus.skill_categories, *candidates))
    used: set[str] = set()
    groups: list[SkillGroup] = []
    for category in categories:
        names: list[str] = []
        for _, skill in sorted(candidates.get(category, [])):
            key = _normalize_skill(skill)
            if key in used:
                continue
            used.add(key)
            names.append(skill)
            if len(names) == MAX_SKILLS_PER_GROUP:
                break
        if names:
            groups.append(SkillGroup(category=category, items=", ".join(names)))
        if len(groups) >= max_groups:
            break
    return groups


def append_ranking_log(
    job: Job,
    experiences: list[RankedItem],
    projects: list[RankedItem],
    selected_experience_ids: list[str],
    selected_project_ids: list[str],
    *,
    reused: bool = False,
) -> None:
    """Append every ranked item so thresholds can be tuned after 20–50 applications."""
    RANKING_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().isoformat(timespec="seconds")
    selected_exp = set(selected_experience_ids)
    selected_proj = set(selected_project_ids)
    with RANKING_LOG_PATH.open("a", encoding="utf-8") as handle:
        for item in experiences:
            handle.write(
                json.dumps(
                    {
                        "recorded_at": stamp,
                        "company": job.company,
                        "title": job.title,
                        "kind": "experience",
                        "record_id": item.record_id,
                        "score": item.score,
                        "selected": item.record_id in selected_exp,
                        "explanation": item.explanation,
                        "matched_terms": list(item.matched_terms),
                        "reused": reused,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        for item in projects:
            handle.write(
                json.dumps(
                    {
                        "recorded_at": stamp,
                        "company": job.company,
                        "title": job.title,
                        "kind": "project",
                        "record_id": item.record_id,
                        "score": item.score,
                        "selected": item.record_id in selected_proj,
                        "explanation": item.explanation,
                        "matched_terms": list(item.matched_terms),
                        "reused": reused,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
