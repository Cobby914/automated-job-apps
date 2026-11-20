"""Role-specific evidence preferences and presentation defaults."""

from __future__ import annotations

import re
from dataclasses import dataclass

from jobapps.models import Job, RoleProfile


@dataclass(frozen=True)
class RoleFocus:
    template: str
    terms: tuple[str, ...]
    evidence: tuple[str, ...]
    emphasis: str
    skill_categories: tuple[str, ...] = ()
    section_order: tuple[str, ...] = ("experience", "research", "projects")


ROLE_FOCI: dict[RoleProfile, RoleFocus] = {
    "general": RoleFocus("default", (), (), "Lead with the strongest relevant work and its verified outcome."),
    "backend": RoleFocus(
        "swe", ("back end", "backend", "distributed systems", "rest apis", "data pipelines"),
        ("mk-lending", "fipet", "commit-the-change", "tena", "canvas-notion", "reel-in"),
        "Lead with production APIs, transactions, query behavior, or ingestion and their concrete outcomes.",
        ("Languages", "Backend/Data", "Systems/Tools"),
    ),
    "frontend": RoleFocus(
        "swe", ("front end", "frontend", "ui engineer", "user interfaces", "design systems"),
        ("tena", "commit-the-change", "mk-lending", "reel-in", "personal-website"),
        "Lead with shipped interfaces, admin workflows, rendering performance, and user-facing decisions.",
        ("Languages", "Frontend", "Backend/Data"),
    ),
    "full-stack": RoleFocus(
        "swe", ("full stack", "fullstack", "end to end web"),
        ("tena", "commit-the-change", "mk-lending", "reel-in", "canvas-notion"),
        "Show ownership across the interface, APIs, data model, authentication, and production delivery.",
        ("Languages", "Frontend", "Backend/Data", "Systems/Tools"),
    ),
    "ml": RoleFocus(
        "ai", ("machine learning", "ml engineer", "ml intern", "applied ai", "ai engineer", "data science",
               "computer vision", "perception", "model evaluation", "model training", "pytorch"),
        ("uci-scalesense", "tumor-classification", "genome-sequencing", "mk-lending", "unity-rl"),
        "Lead with experimental design, data preparation, evaluation methods, observed findings, and limits. "
        "Use production data work as supporting evidence.",
        ("Languages", "AI/ML", "Backend/Data", "Systems/Tools"),
        ("research", "projects", "experience"),
    ),
    "simulation": RoleFocus(
        "ai", ("simulation", "simulator", "digital twin", "synthetic data", "scenario generation", "carla", "sumo"),
        ("uci-scalesense", "unity-rl", "mk-lending", "emg-robotic-arm"),
        "Lead with simulator architecture, synchronized capture, configurable campaigns, and repeatable data generation.",
        ("Languages", "Simulation", "AI/ML", "Systems/Tools"),
        ("research", "experience", "projects"),
    ),
    "compilers": RoleFocus(
        "swe", ("compiler", "compilers", "llvm", "code generation", "program analysis", "toolchain"),
        ("unix-shell", "mk-lending"),
        "Lead with transferable systems fundamentals including C, POSIX, processes, and I/O. "
        "Flag any compiler-specific requirements that have no corresponding project evidence.",
        ("Languages", "Systems/Tools", "Backend/Data"),
        ("projects", "experience", "research"),
    ),
    "embedded": RoleFocus(
        "swe", ("embedded", "firmware", "flight software", "flight controls", "microcontroller", "rtos"),
        ("smart-step", "unix-shell", "emg-robotic-arm", "uci-scalesense", "mk-lending"),
        "Lead with actual hardware and sensor integration, C/POSIX, and test methods. "
        "Keep simulation and in-progress prototypes distinct from deployed or flight-qualified firmware.",
        ("Languages", "Systems/Tools", "Simulation", "Backend/Data"),
        ("projects", "experience", "research"),
    ),
}

EVIDENCE_TERMS: dict[RoleProfile, tuple[str, ...]] = {
    "general": (),
    "backend": ("api", "apis", "transactional", "schema", "query", "latency", "etl", "ingestion"),
    "frontend": ("react", "rendering", "dashboard", "interface", "portal", "responsive", "ui"),
    "full-stack": ("react", "apis", "postgresql", "authentication", "admin", "production", "full-stack"),
    "ml": ("evaluation", "evaluating", "compared", "grid search", "grad-cam", "dataset qa", "neural classifiers"),
    "simulation": ("carla", "sumo", "synchronized", "campaign", "repeatable", "traffic seeds", "radar layouts"),
    "compilers": ("posix", "process", "processes", "pipeline", "file descriptors", "redirection"),
    "embedded": ("esp32", "sensors", "hardware", "platformio", "arduino", "buzzer"),
}

SPECIALIZED_REQUIREMENTS: dict[RoleProfile, tuple[str, ...]] = {
    "compilers": ("LLVM", "MLIR", "compiler optimization", "code generation", "IR lowering"),
    "embedded": ("RTOS", "real-time operating systems", "flight software", "flight controls", "device drivers"),
}


def normalized_words(text: str) -> str:
    return " " + " ".join(re.findall(r"[a-z0-9+#]+", text.casefold())) + " "


def select_role_profile(job: Job, template: str) -> RoleProfile:
    if job.role_profile != "auto":
        return job.role_profile
    title = normalized_words(job.title)
    description = normalized_words(job.description)
    scores = {
        profile: (
            sum(f" {term} " in title for term in focus.terms),
            profile in SPECIALIZED_REQUIREMENTS and any(f" {term} " in title for term in focus.terms),
            sum(f" {term} " in description for term in focus.terms),
        )
        for profile, focus in ROLE_FOCI.items()
    }
    best = max(scores, key=scores.__getitem__)
    if scores[best][0] or scores[best][2] >= 2:
        return best
    if job.template.strip().casefold() == "ai" or template == "ai" and scores["ml"][2]:
        return "ml"
    return "general"
