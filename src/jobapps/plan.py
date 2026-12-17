"""Build an ApplicationPlan from the career bank and a job posting."""

from __future__ import annotations

from jobapps.career import CanonicalBullet, CareerBank, ExperienceRecord, ProjectRecord
from jobapps.eligibility import assess_eligibility
from jobapps.models import ApplicationPlan, Job, LayoutBudget, RankedSelection, RoleProfile, is_stack_bullet
from jobapps.profiles import EVIDENCE_TERMS, ROLE_FOCI, SPECIALIZED_REQUIREMENTS, normalized_words, select_role_profile
from jobapps.ranking import (
    append_ranking_log,
    rank_experiences,
    rank_projects,
    score_record_detailed,
    select_courses,
    select_ranked,
    select_profile_skills,
    select_skills,
    select_template,
    tokenize,
)


DEFAULT_LAYOUT = LayoutBudget()


def layout_for_template(template: str, layout: LayoutBudget | None = None) -> LayoutBudget:
    """AI resumes get a fuller Research section; other tracks stay tighter."""
    budget = (layout or DEFAULT_LAYOUT).model_copy()
    if template.strip().casefold() == "ai":
        budget = budget.model_copy(update={"max_research_bullets": 4})
    else:
        budget = budget.model_copy(update={"max_research_bullets": 2})
    return budget


def _selections(ranked_items, selected_ids: list[str]) -> list[RankedSelection]:
    lookup = {item.record_id: item for item in ranked_items}
    selections: list[RankedSelection] = []
    for index, record_id in enumerate(selected_ids, start=1):
        item = lookup.get(record_id)
        if item is None:
            continue
        selections.append(
            RankedSelection(
                record_id=item.record_id,
                score=item.score,
                priority=index,
                explanation=item.explanation,
                matched_terms=list(item.matched_terms),
            )
        )
    return selections


def _profile_layout(template: str, profile: RoleProfile, layout: LayoutBudget | None) -> LayoutBudget:
    budget = layout_for_template(template, layout)
    if layout is not None or profile == "general":
        return budget
    if profile == "ml":
        return budget.model_copy(update={
            "min_experiences": 1, "max_experiences": 2, "min_experience_bullets": 1,
            "max_experience_bullets": 2, "max_research_bullets": 4,
        })
    if profile in {"simulation", "compilers", "embedded"}:
        return budget.model_copy(update={
            "min_experiences": 1, "max_experiences": 2, "min_experience_bullets": 1,
            "max_experience_bullets": 2, "min_projects": 1,
        })
    return budget.model_copy(update={"min_experiences": 2, "max_experiences": 3, "min_projects": 1})


def _evidence_order(job: Job, profile: RoleProfile, record: ExperienceRecord | ProjectRecord) -> list[str]:
    terms = [normalized_words(term) for term in EVIDENCE_TERMS[profile]]
    job_tokens = tokenize(job.title + " " + job.description)
    sources = {item.id: item.text for item in [*record.facts, *record.metrics]}
    lead_bullet = record.lead_bullet if isinstance(record, ExperienceRecord) else ""

    def priority(bullet: CanonicalBullet) -> tuple[bool, int]:
        proof = " ".join([bullet.text, *(sources[sid] for sid in bullet.sources)])
        proof_words = normalized_words(proof)
        matches = sum(term in proof_words for term in terms)
        return bullet.id == lead_bullet, 3 * matches + len(tokenize(proof) & job_tokens)

    bullets = [bullet for bullet in record.bullets if not is_stack_bullet(bullet.text)]
    # Pick the strongest role-specific wording for each accomplishment.
    best: dict[str, str] = {}
    for bullet in sorted(bullets, key=priority, reverse=True):
        best.setdefault(bullet.alternative_group or bullet.id, bullet.id)
    return list(best.values())


def _evidence_gaps(job: Job, profile: RoleProfile, bank: CareerBank) -> list[str]:
    requirements = SPECIALIZED_REQUIREMENTS.get(profile, ())
    if not requirements:
        return []
    job_words = normalized_words(f"{job.title} {job.description}")
    evidence = normalized_words(" ".join(
        text for record in [*bank.experiences, *bank.projects]
        for text in [*record.technologies, *(fact.text for fact in record.facts)]
    ))
    return [term for term in requirements if normalized_words(term) in job_words and normalized_words(term) not in evidence]


def build_application_plan(
    job: Job,
    bank: CareerBank,
    layout: LayoutBudget | None = None,
    reuse: ApplicationPlan | None = None,
    *,
    log_ranking: bool = True,
) -> ApplicationPlan:
    template, reason, auto = select_template(job)
    profile = select_role_profile(job, template)
    focus = ROLE_FOCI[profile]
    if auto and profile != "general":
        template, reason = focus.template, f"Selected the {profile} role profile."
    budget = _profile_layout(template, profile, layout)
    research = bank.research_experiences()
    research_ids = [item.id for item in research]
    exp_ranked = rank_experiences(job, bank, template, profile)
    proj_ranked = rank_projects(job, bank, template, profile)

    exp_selected = select_ranked(
        exp_ranked,
        min_count=budget.min_experiences,
        max_count=budget.max_experiences,
    )
    proj_selected = select_ranked(
        proj_ranked,
        min_count=budget.min_projects,
        max_count=budget.max_projects,
    )
    experience_ids = [item.record_id for item in exp_selected]
    project_ids = [item.record_id for item in proj_selected]

    sections = {"experience": experience_ids, "research": research_ids, "projects": project_ids}
    section_order = focus.section_order
    if profile == "general" and template == "ai":
        section_order = ("research", "experience", "projects")
    resume_priorities = [item for section in section_order for item in sections[section]]
    records = [bank.record_by_id(record_id) for record_id in resume_priorities]
    ranked = sorted(
        (score_record_detailed(job, item, template, profile) for item in records),
        key=lambda item: item.score,
        reverse=True,
    )
    cover_sources = list(dict.fromkeys([
        *resume_priorities[:1], *experience_ids[:1], *(item.record_id for item in ranked),
    ]))[:3]

    if profile == "general":
        skill_groups = select_skills(job, bank.skills, template, max_groups=budget.max_skill_groups)
    else:
        skill_groups = select_profile_skills(job, bank.skills, profile, records, max_groups=budget.max_skill_groups)
    budget.min_skill_groups = min(budget.min_skill_groups, len(skill_groups))
    coursework = select_courses(bank.courses, template, max_count=budget.max_courses)
    reused = (
        reuse is not None and reuse.template == template and reuse.role_profile == profile
        and reuse.experience_ids == experience_ids and reuse.project_ids == project_ids
        and reuse.skill_groups == skill_groups
    )
    if reused:
        reason += " Reused ranking from a similar posting."
    if log_ranking:
        append_ranking_log(job, exp_ranked, proj_ranked, experience_ids, project_ids, reused=reused)

    return ApplicationPlan(
        template=template,
        template_reason=reason,
        role_profile=profile,
        role_focus=focus.emphasis,
        eligibility=assess_eligibility(job),
        evidence_bullet_ids={record.id: _evidence_order(job, profile, record) for record in records},
        evidence_gaps=_evidence_gaps(job, profile, bank),
        section_order=list(section_order),
        experience_ids=experience_ids,
        research_ids=research_ids,
        project_ids=project_ids,
        coursework=coursework,
        skill_groups=skill_groups,
        layout=budget,
        cover_letter=job.cover_letter,
        cover_letter_source_ids=cover_sources,
        resume_priorities=resume_priorities,
        experience_scores=_selections(exp_ranked, experience_ids),
        project_scores=_selections(proj_ranked, project_ids),
    )


def selected_experiences(plan: ApplicationPlan, bank: CareerBank) -> list[ExperienceRecord]:
    lookup = bank.experience_by_id()
    return [lookup[record_id] for record_id in plan.experience_ids if record_id in lookup]


def selected_research(plan: ApplicationPlan, bank: CareerBank) -> list[ExperienceRecord]:
    lookup = bank.experience_by_id()
    return [lookup[record_id] for record_id in plan.research_ids if record_id in lookup]


def selected_projects(plan: ApplicationPlan, bank: CareerBank) -> list[ProjectRecord]:
    lookup = bank.project_by_id()
    return [lookup[record_id] for record_id in plan.project_ids if record_id in lookup]
