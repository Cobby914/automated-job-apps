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

_SKILL_ALIASES = {
    "aws": ("Amazon Web Services", "AWS cloud services"),
    "azure": ("Microsoft Azure",),
    "c#": ("C sharp", "CSharp"),
    "c++": ("C++11", "C++14", "C++17", "C++20", "C++23"),
    "camera/radar sensor fusion": ("camera-radar fusion", "radar-camera fusion", "sensor fusion"),
    "data structures and algorithms": ("data structures & algorithms",),
    "firebase cli": ("Firebase command line tools",),
    "html/css": ("HTML and CSS", "HTML", "CSS"),
    "integration testing": ("integration tests", "integration test"),
    "linux/unix": ("Linux", "Unix"),
    "next.js": ("NextJS", "Next JS"),
    "node.js": ("NodeJS", "Node JS"),
    "object-oriented programming": ("object oriented programming", "OOP"),
    "oauth 2.0": ("OAuth2",),
    "postgresql": ("Postgres",),
    "react": ("React.js", "ReactJS"),
    "react native": ("React-Native",),
    "rest apis": ("REST API", "RESTful APIs", "RESTful API"),
    "scikit-learn": ("scikit learn", "sklearn"),
    "sensor calibration": ("camera calibration", "radar calibration"),
    "tailwind css": ("TailwindCSS", "Tailwind"),
    "unit testing": ("unit tests", "unit test"),
}

_SKILL_CATEGORIES = {
    "pandas": "Backend/Data",
    "posix": "Systems/Tools",
    "grad-cam": "AI/ML",
    "pointnet": "AI/ML",
    "radargnn": "AI/ML",
    "tensorboard": "AI/ML",
    "sumo": "Simulation",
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


def select_skills(
    job: Job, skills: SkillsInventory, template: str, *, max_groups: int = 5
) -> list[SkillGroup]:
    """Prioritize posting matches and use the template defaults to fill available space."""
    recommended = list(skills.recommended)
    if template == "ai":
        recommended.sort(key=lambda g: 0 if "ai" in g.category.casefold() else 1)
    elif template == "swe":
        recommended.sort(key=lambda g: 0 if "backend" in g.category.casefold() else 1)

    return _select_skill_groups(
        job,
        skills,
        fallback=[item for group in recommended for item in split_skill_items(group.items)],
        preferred_categories=tuple(group.category for group in recommended),
        max_groups=max_groups,
    )


def select_profile_skills(
    job: Job,
    skills: SkillsInventory,
    role_profile: RoleProfile,
    records: list[ExperienceRecord | ProjectRecord],
    *,
    max_groups: int,
) -> list[SkillGroup]:
    """Use posting matches and the configured defaults for this role."""
    fallback = skills.profile_defaults.get(role_profile)
    if fallback is None:
        fallback = [tech for record in records for tech in record.technologies]
    return _select_skill_groups(
        job,
        skills,
        fallback=fallback,
        preferred_categories=ROLE_FOCI[role_profile].skill_categories,
        max_groups=max_groups,
    )


def _select_skill_groups(
    job: Job,
    skills: SkillsInventory,
    *,
    fallback: list[str],
    preferred_categories: tuple[str, ...],
    max_groups: int,
) -> list[SkillGroup]:
    inventory: dict[str, tuple[str, str]] = {}
    for heading, skill in skills.all_skill_items():
        key = _normalize_skill(skill)
        category = "Simulation" if heading == "Autonomy & Simulation" else _compact_category(heading)
        inventory.setdefault(key, (_SKILL_CATEGORIES.get(key, category), skill))
    for group in skills.recommended:
        for skill in split_skill_items(group.items):
            inventory.setdefault(_normalize_skill(skill), (group.category, skill))

    terms = {key: key for key in inventory}
    for key, aliases in _SKILL_ALIASES.items():
        if key in inventory:
            terms.update(dict.fromkeys((_normalize_skill(alias) for alias in aliases), key))
    if not terms:
        return []
    alternatives = "|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True))
    posting = _normalize_skill("\n".join((job.description, job.title, job.notes)))
    # Match the longest spelling first and consume it, so React Native does not also match React.
    matches = dict.fromkeys(
        terms[match.group()]
        for match in re.finditer(rf"(?<![\w+#])(?:{alternatives})(?![\w+#])", posting)
    )

    grouped: dict[str, list[str]] = {}
    fallback_keys = (terms.get(_normalize_skill(skill)) for skill in fallback)
    for key in dict.fromkeys([*matches, *(key for key in fallback_keys if key is not None)]):
        category, _ = inventory[key]
        keys = grouped.setdefault(category, [])
        if len(keys) < MAX_SKILLS_PER_GROUP:
            keys.append(key)

    preference = {category: index for index, category in enumerate(preferred_categories)}
    categories = sorted(
        grouped,
        key=lambda category: (
            -sum(key in matches for key in grouped[category]),
            preference.get(category, len(preference)),
        ),
    )[:max_groups]
    return [
        SkillGroup(category=category, items=", ".join(inventory[key][1] for key in grouped[category]))
        for category in categories
    ]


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
