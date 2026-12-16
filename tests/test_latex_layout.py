"""Rendered layout regression checks (requires a local TeX installation)."""

from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jobapps.latex import compile_tex_with_log, escape_latex, pdf_page_count, render_documents
from jobapps.models import Contact, Education, Experience, Job, Project, SkillGroup, TailoredResume


@unittest.skipUnless(
    shutil.which("tectonic") or (shutil.which("xelatex") and shutil.which("latexmk")),
    "A TeX compiler is needed to measure rendered bullet spacing",
)
class BulletLayoutTests(unittest.TestCase):
    def _compile(self, tex: Path) -> tuple[Path, str]:
        compiler = shutil.which("tectonic")
        if compiler is None:
            return compile_tex_with_log(tex)
        result = subprocess.run(
            [compiler, "--untrusted", "--only-cached", "--keep-logs", str(tex)],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return tex.with_suffix(".pdf"), tex.with_suffix(".log").read_text(encoding="utf-8")

    def test_each_resume_template_compiles_to_one_page(self) -> None:
        resume = TailoredResume(
            experience=[Experience(company="Example Lab", role="Software Engineer", bullets=[
                "Reduced query latency by ~10% in before-and-after tests using per-user Firestore documents.",
            ])],
            research=[Experience(company="Example University", role="Research Assistant", bullets=[
                "Recorded synchronized radar and camera frames for repeatable tests of simulated traffic.",
            ])],
            projects=[Project(name="Assignment Sync", bullets=[
                "Automated daily assignment sync via Canvas and Notion REST APIs using Python and GitHub Actions.",
                "Stack: Python, Canvas API, Notion API, GitHub Actions",
            ])],
            education=[Education(school="Example University", degree="B.S. Computer Science", year="June 2028")],
            skills=[SkillGroup(category="Languages", items="Python, TypeScript")],
        )
        job = Job(company="Example", title="Intern", description="Template test.")
        for template in ("swe", "ai", "default"):
            with self.subTest(template=template), TemporaryDirectory() as tmp:
                tex, _ = render_documents(
                    job, Contact(name="Example Candidate"), resume, None, Path(tmp),
                    template_name=template, compile_pdf=False,
                )
                pdf, log = self._compile(tex)
                self.assertEqual(pdf_page_count(pdf), 1)
                self.assertNotIn(r"Overfull \hbox", log)

    def test_nearly_full_bullets_do_not_add_blank_lines(self) -> None:
        # These single-line bullets produced an empty line in actual packets.
        bullets = [
            "Short control bullet.",
            "Engineered a Python/CARLA pipeline for synchronized radar-camera data, labels, calibration, and actor metadata.",
            "Built a Python sync engine across Canvas and Notion REST APIs, automating task tracking with GitHub Actions.",
        ]
        with TemporaryDirectory() as tmp:
            tex, _ = render_documents(
                Job(company="Example", title="Intern", description="Layout test"),
                Contact(name="Example"),
                TailoredResume(experience=[], projects=[], education=[], skills=[]),
                None, Path(tmp), compile_pdf=False,
            )
            preamble = tex.read_text(encoding="utf-8").split(r"\begin{document}")[0]
            measurements = []
            for index, bullet in enumerate(bullets):
                measurements.append(
                    r"\setbox0=\vbox{\hsize=\textwidth"
                    r"\resumeSubHeadingListStart\item"
                    r"\resumeItemListStart\resumeItem{" + escape_latex(bullet) + "}"
                    r"\resumeItem{Following bullet.}\resumeItemListEnd"
                    r"\resumeSubHeadingListEnd}"
                    + rf"\typeout{{BULLET{index}:\the\ht0}}"
                )
            tex.write_text(
                preamble + "\n\\begin{document}\n" + "\n".join(measurements)
                + "\nLayout check.\n\\end{document}\n", encoding="utf-8",
            )
            _, log = self._compile(tex)
            heights = re.findall(r"BULLET\d:([\d.]+)pt", log)
            self.assertEqual(len(heights), len(bullets), log)
            for height in heights[1:]:
                # Glyph ascenders vary slightly; an extra line adds ~12pt.
                self.assertAlmostEqual(float(height), float(heights[0]), delta=1.0)
