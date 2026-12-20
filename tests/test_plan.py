from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jobapps.career import load_career_bank
from jobapps.generate import career_prompt_block
from jobapps.models import Job, LayoutBudget, split_skill_items
from jobapps.plan import build_application_plan

ROOT = Path(__file__).resolve().parents[1]


class PlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bank = load_career_bank(ROOT / "career")

    def test_plan_respects_layout_budget(self) -> None:
        job = Job(
            company="Stripe",
            title="Backend Engineer",
            description="Python TypeScript PostgreSQL REST APIs Node.js.",
        )
        plan = build_application_plan(job, self.bank)
        self.assertLessEqual(len(plan.experience_ids), plan.layout.max_experiences)
        self.assertGreaterEqual(len(plan.experience_ids), plan.layout.min_experiences)
        self.assertLessEqual(len(plan.project_ids), plan.layout.max_projects)
        self.assertGreaterEqual(len(plan.project_ids), plan.layout.min_projects)
        self.assertTrue(plan.skill_groups)
        self.assertLessEqual(len(plan.skill_groups), plan.layout.max_skill_groups)
        self.assertEqual(plan.template, "swe")
        self.assertTrue(plan.cover_letter)
        self.assertEqual(plan.research_ids, ["uci-scalesense"])
        self.assertNotIn("uci-scalesense", plan.experience_ids)

    def test_plan_includes_explanations_and_priorities(self) -> None:
        job = Job(
            company="Stripe",
            title="Backend Engineer",
            description="Python TypeScript PostgreSQL REST APIs Node.js.",
        )
        plan = build_application_plan(job, self.bank)
        self.assertEqual(len(plan.experience_scores), len(plan.experience_ids))
        self.assertEqual(plan.experience_scores[0].priority, 1)
        self.assertTrue(plan.experience_scores[0].explanation)
        self.assertEqual(plan.resume_priorities[0], plan.experience_ids[0])

    def test_reused_plan_keeps_ids_and_skills(self) -> None:
        job = Job(
            company="Stripe",
            title="Backend Engineer",
            description="Python TypeScript PostgreSQL REST APIs Node.js.",
        )
        original = build_application_plan(job, self.bank)
        similar = job.model_copy(
            update={"description": "Python TypeScript PostgreSQL REST APIs Node.js. Also Kafka."}
        )
        reused = build_application_plan(similar, self.bank, reuse=original)
        self.assertEqual(reused.experience_ids, original.experience_ids)
        self.assertEqual(reused.project_ids, original.project_ids)
        self.assertEqual(reused.skill_groups, original.skill_groups)
        self.assertIn("reused", reused.template_reason.casefold())

    def test_ml_plan_prioritizes_research_and_methods(self) -> None:
        job = Job(
            company="Example",
            title="2027 Machine Learning Engineer Internship, Maritime Digital Production",
            description="Prepare manufacturing datasets, build prototype pipelines, and document model evaluation and limitations.",
        )
        plan = build_application_plan(job, self.bank, log_ranking=False)
        self.assertEqual(plan.role_profile, "ml")
        self.assertEqual(plan.section_order, ["research", "projects", "experience"])
        self.assertEqual(set(plan.project_ids), {"tumor-classification", "genome-sequencing"})
        self.assertEqual(plan.experience_ids[0], "mk-lending")
        self.assertEqual(plan.cover_letter_source_ids[:2], ["uci-scalesense", "mk-lending"])
        self.assertEqual(plan.evidence_bullet_ids["uci-scalesense"][0], "uci-scalesense.bullet.1")
        self.assertLessEqual(plan.layout.max_experiences * plan.layout.max_experience_bullets, 4)
        self.assertEqual(plan.layout.project_bullets, 2)
        for project_id in plan.project_ids:
            self.assertGreaterEqual(len(plan.evidence_bullet_ids[project_id]), plan.layout.project_bullets)
        self.assertEqual(sum("pandas" in group.items for group in plan.skill_groups), 1)
        self.assertTrue(any("DuckDB" in group.items for group in plan.skill_groups))

    def test_skills_follow_each_ml_posting_across_the_full_inventory(self) -> None:
        job = Job(
            company="Example",
            title="Machine Learning Intern",
            description="Use TensorFlow and PyTorch with Docker and Microsoft Azure. Kubernetes is a plus.",
        )
        first = build_application_plan(job, self.bank, log_ranking=False)
        different = job.model_copy(update={"description": "Train agents with PPO and analyze runs in TensorBoard."})
        second = build_application_plan(different, self.bank, reuse=first, log_ranking=False)
        first_skills = {name for group in first.skill_groups for name in split_skill_items(group.items)}
        second_skills = {name for group in second.skill_groups for name in split_skill_items(group.items)}
        self.assertTrue({"TensorFlow", "PyTorch", "Docker", "Azure"} <= first_skills)
        self.assertNotIn("Kubernetes", first_skills)
        self.assertTrue({"PPO", "TensorBoard"} <= second_skills)
        self.assertNotIn("Docker", second_skills)

    def test_general_plan_keeps_a_matching_group_with_a_tight_budget(self) -> None:
        job = Job(company="Example", title="Software Intern", description="Use TailwindCSS.", role_profile="general")
        plan = build_application_plan(job, self.bank, layout=LayoutBudget(max_skill_groups=1), log_ranking=False)
        self.assertEqual(len(plan.skill_groups), 1)
        self.assertEqual(plan.skill_groups[0].category, "Frontend")
        self.assertEqual(plan.skill_groups[0].items, "Tailwind CSS")

    def test_all_profiles_use_the_active_bank_and_relevant_defaults(self) -> None:
        first_defaults = {
            "general": "Python",
            "backend": "REST APIs",
            "frontend": "React",
            "full-stack": "TypeScript",
            "ml": "PyTorch",
            "simulation": "CARLA",
            "compilers": "C",
            "embedded": "ESP32",
        }
        for profile, first_skill in first_defaults.items():
            with self.subTest(profile=profile):
                job = Job(company="Example", title="Intern", description="Join our team.", role_profile=profile)
                plan = build_application_plan(job, self.bank, log_ranking=False)
                self.assertEqual(split_skill_items(plan.skill_groups[0].items)[0], first_skill)

                job = job.model_copy(update={"description": "Experience with NoSQL and Kubernetes."})
                matched = build_application_plan(job, self.bank, log_ranking=False)
                self.assertEqual(split_skill_items(matched.skill_groups[0].items)[0], "NoSQL")
                self.assertFalse(any("Kubernetes" in group.items for group in matched.skill_groups))

    def test_systems_profiles_only_include_backend_skills_when_matched(self) -> None:
        for title in ("Compiler Engineer", "Embedded Software Engineer"):
            with self.subTest(title=title):
                job = Job(company="Example", title=title, description="Join our team.")
                plan = build_application_plan(job, self.bank, log_ranking=False)
                self.assertNotIn("Backend/Data", {group.category for group in plan.skill_groups})

                job = job.model_copy(update={"description": "Integrate with Node.js and Postgres services."})
                matched = build_application_plan(job, self.bank, log_ranking=False)
                self.assertEqual(matched.skill_groups[0].category, "Backend/Data")
                self.assertEqual(split_skill_items(matched.skill_groups[0].items), ["Node.js", "PostgreSQL"])

    def test_writer_receives_one_ranked_version_of_each_fix(self) -> None:
        job = Job(company="Example", title="Simulation Engineer", description="CARLA and Unity simulation")
        plan = build_application_plan(job, self.bank, log_ranking=False)
        payload = json.loads(career_prompt_block(self.bank, plan))
        records = {r["id"]: r for r in payload["projects"] + payload["research"]}
        for key, alternatives in (("uci-scalesense", (5, 9)), ("unity-rl", (1, 3))):
            bullets = records[key]["bullets"]
            ids = [b["id"] for b in bullets if not b["text"].startswith("Stack:")]
            self.assertEqual(ids, plan.evidence_bullet_ids[key])
            self.assertEqual(sum(f"{key}.bullet.{n}" in ids for n in alternatives), 1)
        self.assertTrue(records["unity-rl"]["bullets"][-1]["text"].startswith("Stack:"))

    def test_other_profiles_have_distinct_evidence_and_surface_specialized_gaps(self) -> None:
        cases = (
            ("Backend Engineer", "Build REST APIs in Node.js and PostgreSQL.", "backend", "canvas-notion", "experience", []),
            ("Frontend Engineer", "Build accessible React interfaces.", "frontend", "reel-in", "experience", []),
            ("Full-Stack Engineer", "Ship dashboards, APIs, and auth.", "full-stack", "reel-in", "experience", []),
            ("Simulation Engineer", "Build repeatable CARLA scenarios.", "simulation", "unity-rl", "research", []),
            ("Compiler Backend Engineer", "Develop LLVM code generation.", "compilers", "unix-shell", "projects", ["LLVM", "code generation"]),
            ("Flight Software Intern", "Develop embedded firmware using RTOS.", "embedded", "smart-step", "projects", ["RTOS", "flight software"]),
        )
        for title, description, profile, project, section, gaps in cases:
            with self.subTest(profile=profile):
                job = Job(company="Example", title=title, description=description)
                plan = build_application_plan(job, self.bank, log_ranking=False)
                self.assertEqual(plan.role_profile, profile)
                self.assertIn(project, plan.project_ids)
                self.assertEqual(plan.section_order[0], section)
                self.assertEqual(plan.evidence_gaps, gaps)


if __name__ == "__main__":
    unittest.main()
