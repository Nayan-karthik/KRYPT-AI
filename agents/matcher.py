"""Agent 2: Job Requirement & Skill Matching Agent."""

from __future__ import annotations

import json
from typing import List

from llm_client import GeminiStructuredClient
from models import (
    CandidateProfile,
    JobRequirements,
    MatchedSkill,
    SkillMatchLLMOutput,
    SkillMatchResult,
)

MATCHER_SYSTEM_PROMPT = """You are Agent 2 (Job Requirement & Skill Matching Agent).

Evaluate the candidate's extracted CandidateProfile against the JobRequirements with strict precision and high synonym recall.

CRITICAL RULES:
1. PRECISION (No False Positives):
   - NEVER claim a skill match unless it is explicitly supported in the candidate's skills, experience, projects, or certifications.
   - Every item in matched_must_have_skills and matched_nice_to_have_skills MUST include a verbatim evidence_quote copied from the CandidateProfile.
2. RECALL (Valid Equivalents & Synonyms):
   - Recognize standard technical equivalents:
     * Postgres / PSQL -> PostgreSQL
     * React.js / ReactJS -> React
     * AWS EC2 / S3 / Lambda / ECS / EKS -> AWS
     * K8s -> Kubernetes
     * PyTest -> pytest
     * GitHub Actions / GitLab CI / Jenkins -> CI/CD
     * FastAPI / Flask / Django -> Python Web Frameworks (only if JD asks for web frameworks, not the specific framework)
     * Chroma / Pinecone / FAISS / Qdrant -> Vector Databases
   - Do NOT treat unrelated skills as matches (e.g., Excel != PostgreSQL, Java != JavaScript).
3. EXPERIENCE RELEVANCE AUDIT:
   - Evaluate relevance strictly against THIS JobRequirements domain and title.
   - Explicitly identify non-relevant roles (e.g., retail, hospitality, sales, civil engineering, unrelated tutoring) in irrelevant_experience_notes so they NEVER inflate relevant experience.
   - Set verified_relevant_years_for_jd to the sum (in years) ONLY of roles directly relevant to this specific JD.
4. SUB-SCORES (0.0 to 10.0 each) with concrete justifications:
   - must_have_skills_score: Proportion and depth of matched must-have skills.
   - nice_to_have_skills_score: Proportion and depth of matched nice-to-have skills (if JD lists none, score 7.0 neutral or based on adjacent strengths).
   - relevant_experience_score: Relevant years vs min_years_relevant_experience AND depth of relevant responsibilities (penalize heavily when most tenure is irrelevant or dates are missing).
   - education_and_certs_score: Alignment with required_education and required_certifications (penalize if education section is missing).
5. MISSING JD CRITERIA:
   - Flag every mandatory JD criterion not satisfied (e.g., minimum relevant years shortfall, missing required degree, missing mandatory certification, missing must-have skills)."""


def _filter_valid_matches(
    matches: List[MatchedSkill],
    allowed_jd_skills: List[str],
    profile_blob_lower: str,
) -> List[MatchedSkill]:
    """Keep only verified matches grounded in the candidate profile without duplicates."""
    allowed_map = {s.strip().lower(): s.strip() for s in allowed_jd_skills if s.strip()}
    seen_jd = set()
    verified: List[MatchedSkill] = []

    for item in matches:
        jd_key = item.jd_skill.strip().lower()
        resume_skill = item.matched_resume_skill.strip()
        quote = item.evidence_quote.strip()

        if not resume_skill or not quote:
            continue
        if allowed_map and jd_key not in allowed_map:
            continue
        if jd_key in seen_jd:
            continue

        # Verify that the resume skill (or its tokens) or quote snippet exists in the profile
        skill_tokens = [
            tok.strip().lower()
            for tok in resume_skill.replace("/", " ").replace(",", " ").split()
            if len(tok.strip()) >= 2
        ]
        quote_clean = quote.strip("\"' .").lower()
        in_profile = (
            resume_skill.lower() in profile_blob_lower
            or (len(quote_clean) >= 8 and quote_clean[:18] in profile_blob_lower)
            or (bool(skill_tokens) and all(tok in profile_blob_lower for tok in skill_tokens))
        )
        if not in_profile:
            continue

        seen_jd.add(jd_key)
        canonical_jd_skill = allowed_map.get(jd_key, item.jd_skill.strip())
        verified.append(
            MatchedSkill(
                jd_skill=canonical_jd_skill,
                matched_resume_skill=resume_skill,
                evidence_quote=quote,
            )
        )
    return verified


def _post_validate_match(
    raw: SkillMatchLLMOutput,
    profile: CandidateProfile,
    jd: JobRequirements,
) -> SkillMatchResult:
    """Apply deterministic precision/recall validation and missing-criteria checks."""
    profile_blob_lower = json.dumps(profile.model_dump(), ensure_ascii=False).lower()

    matched_must = _filter_valid_matches(
        raw.matched_must_have_skills, jd.must_have_skills, profile_blob_lower
    )
    matched_nice = _filter_valid_matches(
        raw.matched_nice_to_have_skills, jd.nice_to_have_skills, profile_blob_lower
    )

    matched_must_keys = {m.jd_skill.lower() for m in matched_must}
    missing_must = [
        skill for skill in jd.must_have_skills if skill.strip().lower() not in matched_must_keys
    ]

    # Ensure missing_jd_criteria captures experience shortfall if present
    missing_criteria = list(dict.fromkeys(c.strip() for c in raw.missing_jd_criteria if c.strip()))
    if (
        jd.min_years_relevant_experience > 0
        and raw.verified_relevant_years_for_jd + 0.05 < jd.min_years_relevant_experience
    ):
        shortfall_msg = (
            f"Minimum {jd.min_years_relevant_experience:.1f} relevant years required "
            f"(verified {raw.verified_relevant_years_for_jd:.1f} yrs)"
        )
        if not any("relevant years" in c.lower() or "experience" in c.lower() for c in missing_criteria):
            missing_criteria.append(shortfall_msg)

    # Deterministic Recall & Precision metrics
    if jd.must_have_skills:
        skill_recall = round(len(matched_must) / len(jd.must_have_skills), 3)
    else:
        skill_recall = 1.0

    total_matched = len(matched_must) + len(matched_nice)
    if profile.skills:
        skill_precision = round(min(1.0, total_matched / len(profile.skills)), 3)
    else:
        skill_precision = 0.0

    return SkillMatchResult(
        candidate_id=profile.candidate_id,
        matched_must_have_skills=matched_must,
        matched_nice_to_have_skills=matched_nice,
        missing_must_have_skills=missing_must,
        irrelevant_experience_notes=raw.irrelevant_experience_notes,
        verified_relevant_years_for_jd=round(max(0.0, raw.verified_relevant_years_for_jd), 1),
        must_have_skills_score=raw.must_have_skills_score,
        must_have_skills_justification=raw.must_have_skills_justification,
        nice_to_have_skills_score=raw.nice_to_have_skills_score,
        nice_to_have_skills_justification=raw.nice_to_have_skills_justification,
        relevant_experience_score=raw.relevant_experience_score,
        relevant_experience_justification=raw.relevant_experience_justification,
        education_and_certs_score=raw.education_and_certs_score,
        education_and_certs_justification=raw.education_and_certs_justification,
        missing_jd_criteria=missing_criteria,
        skill_precision=skill_precision,
        skill_recall=skill_recall,
    )


async def match_candidate_to_jd(
    profile: CandidateProfile,
    jd: JobRequirements,
    llm: GeminiStructuredClient,
) -> SkillMatchResult:
    """Match a cached CandidateProfile against structured JobRequirements."""
    prompt = (
        "JOB REQUIREMENTS:\n"
        f"{jd.model_dump_json(indent=2)}\n\n"
        "CANDIDATE PROFILE (extracted facts only):\n"
        f"{profile.model_dump_json(indent=2)}\n\n"
        "Perform strict skill matching, irrelevant-experience separation, sub-scoring, "
        "and missing criteria detection."
    )

    raw_output = await llm.generate_structured(
        prompt=prompt,
        system_instruction=MATCHER_SYSTEM_PROMPT,
        response_schema=SkillMatchLLMOutput,
        temperature=0.0,
    )
    return _post_validate_match(raw_output, profile, jd)
