"""Agent 1: Resume Extraction Agent & Job Requirement Extractor."""

from __future__ import annotations

from typing import Optional, Tuple

from cache_manager import ProfileCacheManager
from llm_client import GeminiStructuredClient
from models import (
    CandidateProfile,
    ExtractedJDSchema,
    ExtractedResumeSchema,
    JobRequirements,
)
from parsers import ResumeDocument

EXTRACTION_SYSTEM_PROMPT = """You are Agent 1 (Resume Extraction Agent) in a high-precision hiring pipeline.

STRICT RULES:
1. Extract ONLY facts explicitly written in the resume text. NEVER guess, infer, or hallucinate unstated skills, dates, companies, degrees, or metrics.
2. Skills: List technical and domain skills explicitly present in the resume. Normalize casing and spacing, but NEVER add implied technologies (e.g., if only Python is written, do NOT add Django or Docker).
3. Experience: For every job/internship/role, extract title, company, start_date, end_date, duration_months (0 if dates are missing/ambiguous), responsibilities, and is_relevant_to_domain (true ONLY for software, data, cloud, DevOps, or AI/ML engineering roles; false for retail, sales, hospitality, civil engineering, tutoring, or unrelated non-tech roles).
4. Totals:
   - total_overall_years_experience: sum of all work durations in years (round to 1 decimal).
   - total_relevant_years_experience: sum ONLY of roles where is_relevant_to_domain is true (round to 1 decimal).
5. Missing Fields: Explicitly list absent or incomplete standard resume fields using clear snake_case tags from:
   "email", "phone", "education", "work_experience", "graduation_year", "employment_dates", "quantified_impact", "certifications", "skills_section".
6. Extraction Warnings: Flag ambiguous/overlapping dates, unexplained gaps, missing dates, vague/unverified claims, or missing contact details.
7. If full_name is missing, set full_name to "Not Provided". Leave missing optional fields as null."""

JD_EXTRACTION_SYSTEM_PROMPT = """You are a Job Description Requirement Parser.
Extract structured job requirements strictly from the provided Job Description text:
- Identify mandatory skills (must_have_skills) vs preferred/bonus skills (nice_to_have_skills).
- Extract minimum required years of relevant experience (0.0 if not stated).
- Extract required education and mandatory certifications if explicitly stated.
Do not invent requirements not present in the JD."""


def _enforce_missing_fields(profile: CandidateProfile) -> CandidateProfile:
    """Deterministically verify and enrich missing_fields and experience totals."""
    missing = set(m.strip().lower() for m in profile.missing_fields if m.strip())

    if not profile.email:
        missing.add("email")
    if not profile.phone:
        missing.add("phone")
    if not profile.education:
        missing.add("education")
    elif any(not edu.graduation_year for edu in profile.education):
        missing.add("graduation_year")

    if not profile.experience:
        missing.add("work_experience")
    elif any(
        (not exp.start_date or not exp.end_date) and exp.duration_months == 0
        for exp in profile.experience
    ):
        missing.add("employment_dates")

    if not profile.certifications:
        missing.add("certifications")
    if not profile.skills:
        missing.add("skills_section")

    # Deduplicate skills while preserving order
    seen_skills = set()
    unique_skills = []
    for skill in profile.skills:
        clean = skill.strip()
        key = clean.lower()
        if clean and key not in seen_skills:
            seen_skills.add(key)
            unique_skills.append(clean)

    profile.skills = unique_skills
    profile.missing_fields = sorted(missing)

    # Recompute experience totals if LLM left them inconsistent with duration_months
    if profile.experience:
        total_months = sum(max(0, exp.duration_months) for exp in profile.experience)
        rel_months = sum(
            max(0, exp.duration_months)
            for exp in profile.experience
            if exp.is_relevant_to_domain
        )
        if total_months > 0:
            profile.total_overall_years_experience = round(total_months / 12.0, 1)
            profile.total_relevant_years_experience = round(rel_months / 12.0, 1)

    return profile


async def extract_candidate_profile(
    doc: ResumeDocument,
    llm: GeminiStructuredClient,
    cache: Optional[ProfileCacheManager] = None,
) -> Tuple[CandidateProfile, bool]:
    """Extract a CandidateProfile from raw resume text, using cache when available.

    Returns (CandidateProfile, was_cache_hit).
    """
    if cache is not None:
        cached = cache.get(doc.content_hash)
        if cached is not None:
            # Update source filename if the same resume was re-uploaded under a new name
            if doc.filename and cached.source_filename != doc.filename:
                cached = cached.model_copy(update={"source_filename": doc.filename})
            return cached, True

    prompt = (
        f"Source filename: {doc.filename}\n\n"
        "Extract the structured CandidateProfile from the following resume text:\n"
        "--- RESUME START ---\n"
        f"{doc.raw_text}\n"
        "--- RESUME END ---"
    )

    extracted = await llm.generate_structured(
        prompt=prompt,
        system_instruction=EXTRACTION_SYSTEM_PROMPT,
        response_schema=ExtractedResumeSchema,
        temperature=0.0,
    )

    profile = CandidateProfile(
        **extracted.model_dump(),
        candidate_id=f"cand_{doc.content_hash[:10]}",
        source_filename=doc.filename,
        content_hash=doc.content_hash,
    )
    profile = _enforce_missing_fields(profile)

    if cache is not None:
        cache.set(profile)

    return profile, False


async def extract_job_requirements(
    jd_text: str,
    llm: GeminiStructuredClient,
) -> JobRequirements:
    """Parse raw Job Description text into structured JobRequirements."""
    prompt = (
        "Parse the following Job Description into structured requirements:\n"
        "--- JOB DESCRIPTION START ---\n"
        f"{jd_text.strip()}\n"
        "--- JOB DESCRIPTION END ---"
    )
    extracted = await llm.generate_structured(
        prompt=prompt,
        system_instruction=JD_EXTRACTION_SYSTEM_PROMPT,
        response_schema=ExtractedJDSchema,
        temperature=0.0,
    )
    return JobRequirements(**extracted.model_dump())
