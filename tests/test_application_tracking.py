from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jobapps.eligibility import assess_eligibility
from jobapps.models import Job
from jobapps.tracking import record_outcome, resume_version


class EligibilityTests(unittest.TestCase):
    def test_degree_deadline_and_graduation_window(self) -> None:
        job = Job(company="Example", title="New Grad Engineer", starts="Fall 2027", description="")
        self.assertEqual(assess_eligibility(job).status, "needs_review")
        job.eligibility.degree_required_by_start = True
        self.assertEqual(assess_eligibility(job).status, "conflict")
        job.starts = "Fall 2028"
        self.assertEqual(assess_eligibility(job).status, "no_conflict_found")
        job.description = "Candidates must graduate between June 2027 and May 2028."
        self.assertEqual(assess_eligibility(job).status, "conflict")

    def test_coop_availability_and_return_to_school(self) -> None:
        job = Job(company="Example", title="Spring 2027 Software Co-op", description="You must return to school.")
        job.eligibility.ends = "August 2027"
        self.assertEqual(assess_eligibility(job).status, "needs_review")
        job.eligibility.availability_confirmed = True
        self.assertEqual(assess_eligibility(job).status, "no_conflict_found")
        job.eligibility.ends = "August 2028"
        self.assertEqual(assess_eligibility(job).status, "conflict")


class OutcomeTests(unittest.TestCase):
    def test_rejection_retains_the_version_actually_submitted(self) -> None:
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            inputs = directory / "inputs"
            inputs.mkdir()
            (inputs / "job.yaml").write_text("company: Example", encoding="utf-8")
            pdf = directory / "resume.pdf"
            pdf.write_bytes(b"%PDF-1.7 submitted")
            submitted_version = resume_version(pdf)
            record_outcome(directory, "applied", submitted_resume=pdf)
            pdf.write_bytes(b"%PDF-1.7 edited later")
            result = record_outcome(directory, "rejected", stage="assessment")
            data = json.loads(result.read_text(encoding="utf-8"))
            self.assertEqual(data["submitted_resume_version"], submitted_version)
            self.assertNotEqual(data["submitted_resume_version"], resume_version(pdf))
            self.assertEqual(data["rejection_stage"], "assessment")

    def test_unknown_submission_and_stage_are_preserved(self) -> None:
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            inputs = directory / "inputs"
            inputs.mkdir()
            (inputs / "job.yaml").write_text("company: Example", encoding="utf-8")
            result = record_outcome(directory, "rejected")
            data = json.loads(result.read_text(encoding="utf-8"))
            self.assertIsNone(data["submitted_resume_version"])
            self.assertEqual(data["rejection_stage"], "unknown")
