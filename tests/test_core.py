"""Unit tests for deterministic ranking, caching, .env loading, and guardrails."""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path

from docx import Document

from agents.extractor import _enforce_missing_fields
from agents.matcher import _post_validate_match
from agents.ranker import rank_candidates
from agents.report_agent import _build_verified_summary, render_markdown_report
from analytics import (
    analyze_authenticity_and_timeline,
    build_skill_coverage_matrix,
    build_talent_matrix_rows,
    compute_score_attribution,
    find_complementary_pairs,
    per_skill_sensitivity_table,
    redact_markdown_report,
    simulate_what_if_skills,
)
from cache_manager import ProfileCacheManager
from config import MissingAPIKeyError, get_gemini_api_key
from models import (
    CandidateEmailDraft,
    CandidateProfile,
    CategoryWeights,
    EducationItem,
    EvaluationReport,
    ExperienceItem,
    ExperienceRelevanceAudit,
    JobRequirements,
    MatchedSkill,
    SkillMatchLLMOutput,
)
from parsers import compute_text_hash, extract_text_from_bytes
from pipeline import ScreeningPipeline, ScreeningResult


class TestConfigAndParsers(unittest.TestCase):
    def test_exclusive_env_file_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            # Even if OS env has a key, missing .env must raise MissingAPIKeyError
            old_env = os.environ.get("GEMINI_API_KEY")
            os.environ["GEMINI_API_KEY"] = "os_env_should_be_ignored"
            try:
                with self.assertRaises(MissingAPIKeyError):
                    get_gemini_api_key(env_path)

                env_path.write_text("GEMINI_API_KEY=your_gemini_api_key_here\n", encoding="utf-8")
                with self.assertRaises(MissingAPIKeyError):
                    get_gemini_api_key(env_path)

                env_path.write_text("GEMINI_API_KEY=AIzaTestKey123456\n", encoding="utf-8")
                self.assertEqual(get_gemini_api_key(env_path), "AIzaTestKey123456")

                # Swapping key in .env works immediately with zero code changes
                env_path.write_text("GEMINI_API_KEY=AIzaSwappedKey789\n", encoding="utf-8")
                self.assertEqual(get_gemini_api_key(env_path), "AIzaSwappedKey789")
            finally:
                if old_env is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = old_env

    def test_txt_parser_and_hash(self) -> None:
        raw = b"Jane Doe\nPython, FastAPI, PostgreSQL"
        text = extract_text_from_bytes("resume.txt", raw)
        self.assertIn("Jane Doe", text)
        h1 = compute_text_hash("Jane Doe\n  Python")
        h2 = compute_text_hash("  Jane Doe  \n\nPython  ")
        self.assertEqual(h1, h2)

    def test_docx_and_pdf_parsers(self) -> None:
        # DOCX round-trip
        doc = Document()
        doc.add_paragraph("Alex Mercer")
        doc.add_paragraph("Skills: Python, FastAPI, Docker")
        buf = io.BytesIO()
        doc.save(buf)
        extracted_docx = extract_text_from_bytes("alex.docx", buf.getvalue())
        self.assertIn("Alex Mercer", extracted_docx)
        self.assertIn("FastAPI", extracted_docx)

        # PDF round-trip via in-memory PyMuPDF document
        import fitz

        pdf_doc = fitz.open()
        page = pdf_doc.new_page()
        page.insert_text((72, 72), "Alex Mercer\nSkills: Python, PostgreSQL, Docker")
        pdf_bytes = pdf_doc.tobytes()
        pdf_doc.close()

        extracted_pdf = extract_text_from_bytes("alex.pdf", pdf_bytes)
        self.assertIn("Alex Mercer", extracted_pdf)
        self.assertIn("PostgreSQL", extracted_pdf)


class TestCachingAndExtractionGuardrails(unittest.TestCase):
    def test_disk_and_memory_profile_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "profiles"
            cache = ProfileCacheManager(cache_dir=cache_dir)
            profile = CandidateProfile(
                candidate_id="cand_abc123",
                full_name="Test Candidate",
                skills=["Python", "Docker"],
                content_hash="abc123hash",
                source_filename="test.txt",
            )
            cache.set(profile)
            self.assertEqual(cache.count_disk_entries(), 1)

            # New cache instance simulates process restart (disk hit)
            cache2 = ProfileCacheManager(cache_dir=cache_dir)
            loaded = cache2.get("abc123hash")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.full_name, "Test Candidate")
            self.assertEqual(cache2.clear(), 1)

    def test_enforce_missing_fields_deterministic(self) -> None:
        profile = CandidateProfile(
            candidate_id="cand_1",
            full_name="Incomplete Candidate",
            email=None,
            phone=None,
            skills=["Python", "python", "FastAPI"],
            experience=[
                ExperienceItem(
                    title="Backend Engineer",
                    company="Acme",
                    duration_months=24,
                    is_relevant_to_domain=True,
                ),
                ExperienceItem(
                    title="Retail Cashier",
                    company="ShopMart",
                    duration_months=36,
                    is_relevant_to_domain=False,
                ),
            ],
        )
        cleaned = _enforce_missing_fields(profile)
        self.assertEqual(cleaned.skills, ["Python", "FastAPI"])
        self.assertIn("email", cleaned.missing_fields)
        self.assertIn("phone", cleaned.missing_fields)
        self.assertIn("education", cleaned.missing_fields)
        self.assertAlmostEqual(cleaned.total_relevant_years_experience, 2.0)
        self.assertAlmostEqual(cleaned.total_overall_years_experience, 5.0)


class TestMatcherRankerAndReport(unittest.TestCase):
    def _sample_jd(self) -> JobRequirements:
        return JobRequirements(
            job_title="Senior Backend Python Engineer",
            domain="Backend Engineering",
            summary="Build Python APIs on AWS.",
            must_have_skills=["Python", "PostgreSQL", "AWS", "Docker"],
            nice_to_have_skills=["Kubernetes"],
            min_years_relevant_experience=4.0,
            weights=CategoryWeights(),
        )

    def test_matcher_rejects_fabricated_skill_and_keeps_synonym(self) -> None:
        jd = self._sample_jd()
        profile = CandidateProfile(
            candidate_id="cand_syn",
            full_name="Synonym Dev",
            email="syn@example.com",
            phone="555-0100",
            skills=["Python", "Postgres", "AWS EC2/S3"],
        )
        raw_match = SkillMatchLLMOutput(
            matched_must_have_skills=[
                MatchedSkill(
                    jd_skill="Python",
                    matched_resume_skill="Python",
                    evidence_quote="Python",
                ),
                MatchedSkill(
                    jd_skill="PostgreSQL",
                    matched_resume_skill="Postgres",
                    evidence_quote="Postgres",
                ),
                MatchedSkill(
                    jd_skill="AWS",
                    matched_resume_skill="AWS EC2/S3",
                    evidence_quote="AWS EC2/S3",
                ),
                MatchedSkill(
                    jd_skill="Docker",
                    matched_resume_skill="Docker",
                    evidence_quote="Docker container experience",  # Fabricated! Not in profile
                ),
            ],
            matched_nice_to_have_skills=[],
            missing_must_have_skills=[],
            verified_relevant_years_for_jd=4.5,
            must_have_skills_score=7.5,
            must_have_skills_justification="3/4 must-have skills matched.",
            nice_to_have_skills_score=0.0,
            nice_to_have_skills_justification="No Kubernetes.",
            relevant_experience_score=8.0,
            relevant_experience_justification="4.5 relevant years.",
            education_and_certs_score=7.0,
            education_and_certs_justification="Standard degree.",
        )
        validated = _post_validate_match(raw_match, profile, jd)
        matched_names = [m.jd_skill for m in validated.matched_must_have_skills]
        self.assertEqual(matched_names, ["Python", "PostgreSQL", "AWS"])
        self.assertEqual(validated.missing_must_have_skills, ["Docker"])
        self.assertAlmostEqual(validated.skill_recall, 0.75)

    def test_deterministic_ranker_math_penalties_and_deltas(self) -> None:
        jd = self._sample_jd()
        strong_p = CandidateProfile(
            candidate_id="cand_strong",
            full_name="Strong Dev",
            email="a@b.com",
            phone="123",
            skills=["Python", "PostgreSQL", "AWS", "Docker"],
            education=[],
            missing_fields=["certifications"],  # non-critical
        )
        strong_m = _post_validate_match(
            SkillMatchLLMOutput(
                matched_must_have_skills=[
                    MatchedSkill(jd_skill="Python", matched_resume_skill="Python", evidence_quote="Python"),
                    MatchedSkill(jd_skill="PostgreSQL", matched_resume_skill="PostgreSQL", evidence_quote="PostgreSQL"),
                    MatchedSkill(jd_skill="AWS", matched_resume_skill="AWS", evidence_quote="AWS"),
                    MatchedSkill(jd_skill="Docker", matched_resume_skill="Docker", evidence_quote="Docker"),
                ],
                verified_relevant_years_for_jd=5.0,
                must_have_skills_score=9.5,
                must_have_skills_justification="All matched",
                nice_to_have_skills_score=8.0,
                nice_to_have_skills_justification="Good",
                relevant_experience_score=9.0,
                relevant_experience_justification="5 yrs",
                education_and_certs_score=8.0,
                education_and_certs_justification="CS",
            ),
            strong_p,
            jd,
        )

        weak_p = CandidateProfile(
            candidate_id="cand_weak",
            full_name="Incomplete Irrelevant",
            email=None,
            phone=None,
            skills=["Python"],
            missing_fields=["email", "phone", "education", "work_experience"],
        )
        weak_m = _post_validate_match(
            SkillMatchLLMOutput(
                matched_must_have_skills=[
                    MatchedSkill(jd_skill="Python", matched_resume_skill="Python", evidence_quote="Python"),
                ],
                verified_relevant_years_for_jd=0.5,
                must_have_skills_score=3.0,
                must_have_skills_justification="1/4 matched",
                nice_to_have_skills_score=0.0,
                nice_to_have_skills_justification="None",
                relevant_experience_score=2.0,
                relevant_experience_justification="Mostly irrelevant",
                education_and_certs_score=0.0,
                education_and_certs_justification="Missing",
            ),
            weak_p,
            jd,
        )

        # Previous rankings reversed to test Rank Delta
        prev = {"cand_strong": 2, "cand_weak": 1}
        ranked = rank_candidates([(weak_p, weak_m), (strong_p, strong_m)], jd, previous_rankings=prev)

        self.assertEqual(ranked[0].candidate_id, "cand_strong")
        self.assertEqual(ranked[0].rank, 1)
        self.assertEqual(ranked[0].rank_delta_display, "↑ +1")
        self.assertEqual(ranked[0].tier, "Strong Fit")
        # 10 * (0.45*9.5 + 0.30*9.0 + 0.15*8.0 + 0.10*8.0) = 89.8
        self.assertAlmostEqual(ranked[0].fit_percentage, 89.8)

        self.assertEqual(ranked[1].candidate_id, "cand_weak")
        self.assertEqual(ranked[1].rank, 2)
        self.assertEqual(ranked[1].rank_delta_display, "↓ -1")
        self.assertEqual(ranked[1].tier, "Weak Fit")
        self.assertGreater(ranked[1].penalty_applied, 0.0)

    def test_report_shows_not_provided_for_missing_fields(self) -> None:
        jd = self._sample_jd()
        profile = CandidateProfile(
            candidate_id="cand_missing",
            full_name="Jordan Taylor",
            email=None,
            phone=None,
            location=None,
            skills=["Python"],
            missing_fields=["email", "phone", "education"],
        )
        match = _post_validate_match(
            SkillMatchLLMOutput(
                verified_relevant_years_for_jd=3.0,
                must_have_skills_score=5.0,
                must_have_skills_justification="Partial",
                nice_to_have_skills_score=0.0,
                nice_to_have_skills_justification="None",
                relevant_experience_score=6.0,
                relevant_experience_justification="3 yrs",
                education_and_certs_score=0.0,
                education_and_certs_justification="Missing",
            ),
            profile,
            jd,
        )
        summary = _build_verified_summary(profile, match)
        self.assertEqual(summary.email, "Not Provided")
        self.assertEqual(summary.phone, "Not Provided")
        self.assertEqual(summary.education_summary, "Not Provided")

        report = EvaluationReport(
            candidate_id="cand_missing",
            full_name="Jordan Taylor",
            rank=1,
            fit_percentage=62.5,
            tier="Moderate Fit",
            executive_verdict="Partial fit with missing contact and education details.",
            verified_candidate_summary=summary,
            experience_relevance_audit=ExperienceRelevanceAudit(audit_summary="3.0 years relevant."),
            missing_info_and_red_flags=["Missing Resume Fields: email, phone, education"],
            recommended_interview_questions=["Please confirm your education background."],
        )
        md = render_markdown_report(report, match, jd)
        self.assertIn("**Email:** Not Provided", md)
        self.assertIn("**Fit Score:** 62.5%", md)


class TestNoveltyAnalyticsAndReweight(unittest.TestCase):
    def test_blind_redaction_pair_synergy_and_reweight(self) -> None:
        jd = JobRequirements(
            job_title="Backend & AI Engineer",
            domain="Engineering",
            summary="Python + Kubernetes",
            must_have_skills=["Python", "Docker", "Kubernetes", "PostgreSQL"],
            nice_to_have_skills=[],
            min_years_relevant_experience=3.0,
            weights=CategoryWeights(),
        )
        p1 = CandidateProfile(
            candidate_id="cand_a",
            full_name="Alice Johnson",
            email="alice@example.com",
            phone="555-1111",
            location="Seattle, WA",
            total_overall_years_experience=7.0,
            total_relevant_years_experience=3.0,
            skills=["Python", "Docker"],
            education=[EducationItem(degree="B.S. CS", institution="Stanford University", graduation_year="2018")],
        )
        m1 = _post_validate_match(
            SkillMatchLLMOutput(
                matched_must_have_skills=[
                    MatchedSkill(jd_skill="Python", matched_resume_skill="Python", evidence_quote="Python"),
                    MatchedSkill(jd_skill="Docker", matched_resume_skill="Docker", evidence_quote="Docker"),
                ],
                verified_relevant_years_for_jd=3.0,
                must_have_skills_score=5.0,
                must_have_skills_justification="2/4",
                nice_to_have_skills_score=7.0,
                nice_to_have_skills_justification="N/A",
                relevant_experience_score=7.0,
                relevant_experience_justification="3 yrs",
                education_and_certs_score=8.0,
                education_and_certs_justification="BS",
            ),
            p1,
            jd,
        )

        p2 = CandidateProfile(
            candidate_id="cand_b",
            full_name="Bob Smith",
            email="bob@example.com",
            phone="555-2222",
            total_overall_years_experience=4.0,
            total_relevant_years_experience=4.0,
            skills=["Kubernetes", "Postgres"],
        )
        m2 = _post_validate_match(
            SkillMatchLLMOutput(
                matched_must_have_skills=[
                    MatchedSkill(jd_skill="Kubernetes", matched_resume_skill="Kubernetes", evidence_quote="Kubernetes"),
                    MatchedSkill(jd_skill="PostgreSQL", matched_resume_skill="Postgres", evidence_quote="Postgres"),
                ],
                verified_relevant_years_for_jd=4.0,
                must_have_skills_score=5.0,
                must_have_skills_justification="2/4",
                nice_to_have_skills_score=7.0,
                nice_to_have_skills_justification="N/A",
                relevant_experience_score=9.0,
                relevant_experience_justification="4 yrs",
                education_and_certs_score=5.0,
                education_and_certs_justification="Missing edu",
            ),
            p2,
            jd,
        )

        ranks = rank_candidates([(p1, m1), (p2, m2)], jd)
        reports = {}
        for r in ranks:
            prof = p1 if r.candidate_id == "cand_a" else p2
            mat = m1 if r.candidate_id == "cand_a" else m2
            rep = EvaluationReport(
                candidate_id=r.candidate_id,
                full_name=r.full_name,
                rank=r.rank,
                fit_percentage=r.fit_percentage,
                tier=r.tier,
                executive_verdict="Test verdict.",
                verified_candidate_summary=_build_verified_summary(prof, mat),
                experience_relevance_audit=ExperienceRelevanceAudit(audit_summary="Audit."),
            )
            rep.markdown_report = render_markdown_report(rep, mat, jd)
            reports[r.candidate_id] = rep

        res = ScreeningResult(
            jd=jd,
            profiles={"cand_a": p1, "cand_b": p2},
            matches={"cand_a": m1, "cand_b": m2},
            rankings=ranks,
            reports=reports,
            cache_hits=2,
            cache_misses=0,
            elapsed_seconds=0.1,
        )

        # Complementary pair covers all 4 must-have skills (100%)
        pairs = find_complementary_pairs(res)
        self.assertEqual(pairs[0]["Combined Must-Have Coverage %"], 100.0)
        self.assertEqual(pairs[0]["Remaining Gaps"], "None (100% Covered)")

        # Skill coverage distinguishes Exact Match vs Synonym Match
        cov_rows, _ = build_skill_coverage_matrix(res)
        bob_row = next(row for row in cov_rows if "Bob Smith" in str(row["Candidate"]))
        self.assertEqual(bob_row["Kubernetes"], "Exact Match")
        self.assertEqual(bob_row["PostgreSQL"], "Synonym Match")
        self.assertEqual(bob_row["Python"], "Missing")

        # Tenure inflation audit catches Alice's 4.0 non-domain years
        matrix_rows = build_talent_matrix_rows(res)
        alice_row = next(row for row in matrix_rows if row["candidate_id"] == "cand_a")
        self.assertEqual(alice_row["Filtered Non-Domain Years"], 4.0)

        # Blind mode masks PII
        redacted = redact_markdown_report(reports["cand_a"], p1, blind_mode=True)
        self.assertNotIn("Alice", redacted)
        self.assertNotIn("alice@example.com", redacted)
        self.assertNotIn("Stanford University", redacted)
        self.assertIn("[REDACTED EMAIL]", redacted)

        # Score attribution + instant 0-API-call reweight_only
        attr = compute_score_attribution(ranks[0], jd)
        self.assertEqual(attr[-1]["Weighted Points"], ranks[0].fit_percentage)

        reweighted = ScreeningPipeline().reweight_only(
            res,
            CategoryWeights(
                must_have_skills=0.10,
                relevant_experience=0.10,
                nice_to_have_skills=0.10,
                education_and_certs=0.70,
            ),
        )
        self.assertEqual(reweighted.rankings[0].candidate_id, "cand_a")
        self.assertEqual(reweighted.cache_misses, 0)

    def test_what_if_sensitivity_and_authenticity_heuristics(self) -> None:
        jd = JobRequirements(
            job_title="Backend Engineer",
            domain="Engineering",
            summary="Python backend",
            must_have_skills=["Python", "Docker", "Kubernetes", "PostgreSQL"],
            nice_to_have_skills=[],
            min_years_relevant_experience=3.0,
            weights=CategoryWeights(),
        )
        p_top = CandidateProfile(
            candidate_id="cand_top",
            full_name="Top Dev",
            email="top@example.com",
            phone="555-0001",
            skills=["Python", "Docker", "Kubernetes", "PostgreSQL"],
            experience=[
                ExperienceItem(
                    title="Backend Engineer",
                    company="TopCo",
                    start_date="Jan 2021",
                    end_date="Dec 2024",
                    duration_months=48,
                    responsibilities=["Built Python, Docker, Kubernetes, and PostgreSQL services."],
                    is_relevant_to_domain=True,
                )
            ],
        )
        m_top = _post_validate_match(
            SkillMatchLLMOutput(
                matched_must_have_skills=[
                    MatchedSkill(jd_skill="Python", matched_resume_skill="Python", evidence_quote="Python"),
                    MatchedSkill(jd_skill="Docker", matched_resume_skill="Docker", evidence_quote="Docker"),
                    MatchedSkill(jd_skill="Kubernetes", matched_resume_skill="Kubernetes", evidence_quote="Kubernetes"),
                    MatchedSkill(jd_skill="PostgreSQL", matched_resume_skill="PostgreSQL", evidence_quote="PostgreSQL"),
                ],
                verified_relevant_years_for_jd=4.0,
                must_have_skills_score=10.0,
                must_have_skills_justification="4/4",
                nice_to_have_skills_score=7.0,
                nice_to_have_skills_justification="N/A",
                relevant_experience_score=9.0,
                relevant_experience_justification="4 yrs",
                education_and_certs_score=8.0,
                education_and_certs_justification="BS",
            ),
            p_top,
            jd,
        )

        # Candidate with buzzword-stuffed skills, overlapping roles, and a 6-month gap
        p_test = CandidateProfile(
            candidate_id="cand_test",
            full_name="Gapped Dev",
            email="gap@example.com",
            phone="555-0002",
            skills=["Python", "Docker", "Rust", "GraphQL"],  # Rust & GraphQL never used in roles
            experience=[
                ExperienceItem(
                    title="Python Engineer",
                    company="CoA",
                    start_date="Jan 2023",
                    end_date="Dec 2024",
                    duration_months=24,
                    responsibilities=["Built Python APIs with Docker containers."],
                    is_relevant_to_domain=True,
                ),
                ExperienceItem(
                    title="Consultant",
                    company="CoB",
                    start_date="Jan 2023",
                    end_date="Jun 2023",
                    duration_months=6,
                    responsibilities=["Part-time consulting."],
                    is_relevant_to_domain=True,
                ),
                ExperienceItem(
                    title="Junior Dev",
                    company="CoC",
                    start_date="Jan 2021",
                    end_date="Jun 2022",
                    duration_months=18,
                    responsibilities=["Maintained Python scripts."],
                    is_relevant_to_domain=True,
                ),
            ],
        )
        m_test = _post_validate_match(
            SkillMatchLLMOutput(
                matched_must_have_skills=[
                    MatchedSkill(jd_skill="Python", matched_resume_skill="Python", evidence_quote="Python"),
                    MatchedSkill(jd_skill="Docker", matched_resume_skill="Docker", evidence_quote="Docker"),
                ],
                verified_relevant_years_for_jd=3.5,
                must_have_skills_score=5.0,
                must_have_skills_justification="2/4",
                nice_to_have_skills_score=7.0,
                nice_to_have_skills_justification="N/A",
                relevant_experience_score=9.5,
                relevant_experience_justification="3.5 yrs",
                education_and_certs_score=8.5,
                education_and_certs_justification="MS",
            ),
            p_test,
            jd,
        )

        ranks = rank_candidates([(p_top, m_top), (p_test, m_test)], jd)
        res = ScreeningResult(
            jd=jd,
            profiles={"cand_top": p_top, "cand_test": p_test},
            matches={"cand_top": m_top, "cand_test": m_test},
            rankings=ranks,
            reports={},
            cache_hits=2,
            cache_misses=0,
            elapsed_seconds=0.1,
        )

        # Feature 1: Empty addition preserves exact rank & fit; verifying both missing skills raises Fit %
        sim_noop = simulate_what_if_skills(res, "cand_test", [])
        self.assertEqual(sim_noop["fit_delta"], 0.0)
        self.assertEqual(sim_noop["simulated_rank"], sim_noop["original_rank"])

        sim = simulate_what_if_skills(res, "cand_test", ["Kubernetes", "PostgreSQL"])
        self.assertGreater(sim["simulated_fit"], sim["original_fit"])
        self.assertEqual(sim["simulated_recall_pct"], 100.0)
        table = per_skill_sensitivity_table(res, "cand_test")
        self.assertEqual(len(table), 2)

        # Feature 2: Authenticity & Timeline checks
        auth = analyze_authenticity_and_timeline(p_test)
        self.assertEqual(auth["unsubstantiated_skills"], ["Rust", "GraphQL"])
        self.assertEqual(auth["substantiated_skills_pct"], 50.0)
        self.assertEqual(len(auth["overlap_flags"]), 1)
        self.assertEqual(len(auth["gap_flags"]), 1)
        self.assertIn("6 months", auth["gap_flags"][0])

        # Feature 7: Email draft schema validation
        draft = CandidateEmailDraft(
            email_type="Constructive Feedback",
            subject="Application Update — Backend Engineer",
            body="Thank you for applying. Strengthening Kubernetes and PostgreSQL will improve fit.",
        )
        self.assertEqual(draft.email_type, "Constructive Feedback")


class TestStreamlitUI(unittest.TestCase):
    def test_app_renders_empty_and_populated_states(self) -> None:
        from streamlit.testing.v1 import AppTest

        # 1. Empty initial state (no sample data preloaded)
        at = AppTest.from_file("app.py", default_timeout=15)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Initial render exceptions: {at.exception}")
        self.assertEqual(len(at.tabs), 4)
        self.assertEqual(at.session_state["jd_text"], "")
        self.assertEqual(at.session_state["resume_docs"], [])

        # 2. Populated state across all 4 tabs (Leaderboard, Reports, Analytics)
        jd = JobRequirements(
            job_title="Backend Engineer",
            domain="Engineering",
            summary="Python backend",
            must_have_skills=["Python", "Docker", "PostgreSQL"],
            nice_to_have_skills=["Kubernetes"],
            min_years_relevant_experience=3.0,
            weights=CategoryWeights(),
        )
        p1 = CandidateProfile(
            candidate_id="cand_ui1",
            full_name="Alice Vance",
            email="alice@example.com",
            phone="555-0101",
            total_overall_years_experience=5.0,
            total_relevant_years_experience=4.0,
            skills=["Python", "Docker", "PostgreSQL"],
            experience=[
                ExperienceItem(
                    title="Backend Dev",
                    company="TechCo",
                    start_date="Jan 2021",
                    end_date="Present",
                    duration_months=48,
                    responsibilities=["Built Python, Docker, PostgreSQL APIs."],
                    is_relevant_to_domain=True,
                )
            ],
        )
        p2 = CandidateProfile(
            candidate_id="cand_ui2",
            full_name="Bob Ross",
            email="bob@example.com",
            phone="555-0102",
            total_overall_years_experience=6.0,
            total_relevant_years_experience=2.0,
            skills=["Python", "Postgres"],
            experience=[
                ExperienceItem(
                    title="Python Dev",
                    company="WebCo",
                    start_date="Jan 2023",
                    end_date="Present",
                    duration_months=24,
                    responsibilities=["Built Python services with Postgres."],
                    is_relevant_to_domain=True,
                )
            ],
        )
        m1 = _post_validate_match(
            SkillMatchLLMOutput(
                matched_must_have_skills=[
                    MatchedSkill(jd_skill="Python", matched_resume_skill="Python", evidence_quote="Python"),
                    MatchedSkill(jd_skill="Docker", matched_resume_skill="Docker", evidence_quote="Docker"),
                    MatchedSkill(jd_skill="PostgreSQL", matched_resume_skill="PostgreSQL", evidence_quote="PostgreSQL"),
                ],
                verified_relevant_years_for_jd=4.0,
                must_have_skills_score=10.0,
                must_have_skills_justification="All",
                nice_to_have_skills_score=7.0,
                nice_to_have_skills_justification="None",
                relevant_experience_score=9.0,
                relevant_experience_justification="4 yrs",
                education_and_certs_score=8.0,
                education_and_certs_justification="BS",
            ),
            p1,
            jd,
        )
        m2 = _post_validate_match(
            SkillMatchLLMOutput(
                matched_must_have_skills=[
                    MatchedSkill(jd_skill="Python", matched_resume_skill="Python", evidence_quote="Python"),
                    MatchedSkill(jd_skill="PostgreSQL", matched_resume_skill="Postgres", evidence_quote="Postgres"),
                ],
                verified_relevant_years_for_jd=2.0,
                must_have_skills_score=6.7,
                must_have_skills_justification="2/3",
                nice_to_have_skills_score=5.0,
                nice_to_have_skills_justification="None",
                relevant_experience_score=6.0,
                relevant_experience_justification="2 yrs",
                education_and_certs_score=7.0,
                education_and_certs_justification="BS",
            ),
            p2,
            jd,
        )
        ranks = rank_candidates([(p1, m1), (p2, m2)], jd, previous_rankings={"cand_ui1": 2, "cand_ui2": 1})
        reports = {}
        for r in ranks:
            prof = p1 if r.candidate_id == "cand_ui1" else p2
            mat = m1 if r.candidate_id == "cand_ui1" else m2
            rep = EvaluationReport(
                candidate_id=r.candidate_id,
                full_name=r.full_name,
                rank=r.rank,
                fit_percentage=r.fit_percentage,
                tier=r.tier,
                executive_verdict="Grounded verdict.",
                verified_candidate_summary=_build_verified_summary(prof, mat),
                experience_relevance_audit=ExperienceRelevanceAudit(audit_summary="Audit."),
            )
            rep.markdown_report = render_markdown_report(rep, mat, jd)
            reports[r.candidate_id] = rep

        res = ScreeningResult(
            jd=jd,
            profiles={"cand_ui1": p1, "cand_ui2": p2},
            matches={"cand_ui1": m1, "cand_ui2": m2},
            rankings=ranks,
            reports=reports,
            cache_hits=2,
            cache_misses=0,
            elapsed_seconds=0.2,
        )
        at2 = AppTest.from_file("app.py", default_timeout=15)
        at2.session_state["screening_result"] = res
        at2.session_state["previous_result"] = res
        at2.run()
        self.assertEqual(len(at2.exception), 0, f"Populated render exceptions: {at2.exception}")


if __name__ == "__main__":
    unittest.main()
