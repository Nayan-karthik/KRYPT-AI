"""Agent 4: Hallucination-Free Evaluation Report Generation Agent."""

from __future__ import annotations

from typing import List, Optional

from llm_client import GeminiStructuredClient
from models import (
    CandidateEmailDraft,
    CandidateProfile,
    EvaluationReport,
    ExperienceRelevanceAudit,
    JobRequirements,
    RankResult,
    ReportSynthesisLLMOutput,
    SkillMatchResult,
    VerifiedCandidateSummary,
)

REPORT_SYSTEM_PROMPT = """You are Agent 4 (Evaluation Report Agent) in an audited hiring pipeline.

STRICT ZERO-HALLUCINATION RULES:
1. Rely EXCLUSIVELY on the provided CandidateProfile, SkillMatchResult, and RankResult JSONs.
2. NEVER invent companies, years, skills, degrees, certifications, or contact info. If a field is missing, refer to it as "Not Provided".
3. Always cite the exact Fit Percentage (XX.X%) and Rank from RankResult without recalculating.
4. Generate 3 to 5 sharp, specific interview questions directly targeting:
   - Missing must-have skills
   - Missing JD criteria or verified experience gaps
   - Ambiguous dates / missing information / unverified claims
   - Deep-dive verification of the candidate's claimed relevant projects or synonym skills."""


def _build_verified_summary(
    profile: CandidateProfile,
    match: SkillMatchResult,
) -> VerifiedCandidateSummary:
    """Build strictly grounded candidate summary with explicit 'Not Provided' markers."""
    if profile.education:
        edu_parts = []
        for ed in profile.education:
            yr = ed.graduation_year if ed.graduation_year else "Year Not Provided"
            gpa = f" | {ed.gpa_or_grade}" if ed.gpa_or_grade else ""
            edu_parts.append(f"{ed.degree} — {ed.institution} ({yr}{gpa})")
        edu_summary = "; ".join(edu_parts)
    else:
        edu_summary = "Not Provided"

    certs_summary = ", ".join(profile.certifications) if profile.certifications else "Not Provided"

    return VerifiedCandidateSummary(
        full_name=profile.full_name or "Not Provided",
        email=profile.email or "Not Provided",
        phone=profile.phone or "Not Provided",
        location=profile.location or "Not Provided",
        education_summary=edu_summary,
        certifications_summary=certs_summary,
        verified_relevant_years=match.verified_relevant_years_for_jd,
        total_overall_years=profile.total_overall_years_experience,
    )


def _format_role_line(
    title: str,
    company: str,
    start: Optional[str],
    end: Optional[str],
    months: int,
) -> str:
    period = f"{start or 'Unknown'} – {end or 'Unknown'}" if (start or end) else "Dates Not Provided"
    dur = f"{months} mos" if months > 0 else "Duration Not Provided"
    return f"{title} at {company} ({period}, {dur})"


def _build_red_flags(
    profile: CandidateProfile,
    match: SkillMatchResult,
    rank: RankResult,
) -> List[str]:
    flags: List[str] = []
    if profile.missing_fields:
        flags.append(f"Missing Resume Fields: {', '.join(profile.missing_fields)}")
    for warning in profile.extraction_warnings:
        flags.append(f"Extraction Warning: {warning}")
    for criterion in match.missing_jd_criteria:
        flags.append(f"Missing JD Criterion: {criterion}")
    for penalty_reason in rank.penalty_reasons:
        flags.append(f"Score Penalty: {penalty_reason}")
    return flags


def render_markdown_report(report: EvaluationReport, match: SkillMatchResult, jd: JobRequirements) -> str:
    """Deterministically render an EvaluationReport into clean Markdown."""
    s = report.verified_candidate_summary
    audit = report.experience_relevance_audit

    lines: List[str] = [
        f"# Candidate Evaluation Report: {report.full_name}",
        f"**Target Role:** {jd.job_title}  ",
        f"**Rank:** #{report.rank} | **Fit Score:** {report.fit_percentage:.1f}% | **Tier:** {report.tier}",
        "",
        "## 1. Executive Verdict",
        report.executive_verdict,
        "",
        "## 2. Verified Candidate Summary",
        f"- **Full Name:** {s.full_name}",
        f"- **Email:** {s.email}",
        f"- **Phone:** {s.phone}",
        f"- **Location:** {s.location}",
        f"- **Education:** {s.education_summary}",
        f"- **Certifications:** {s.certifications_summary}",
        f"- **Verified Relevant Experience (for this JD):** {s.verified_relevant_years:.1f} years",
        f"- **Total Overall Experience:** {s.total_overall_years:.1f} years",
        "",
        "## 3. Skill Match Breakdown",
        f"- **Must-Have Skills Score:** {match.must_have_skills_score:.1f}/10.0 — {match.must_have_skills_justification}",
        f"- **Nice-to-Have Skills Score:** {match.nice_to_have_skills_score:.1f}/10.0 — {match.nice_to_have_skills_justification}",
        f"- **Skill Recall (Must-Have):** {match.skill_recall * 100:.1f}% | **Skill Precision:** {match.skill_precision * 100:.1f}%",
        "",
        "### Matched Must-Have Skills",
    ]

    if report.matched_must_have_skills:
        for m in report.matched_must_have_skills:
            lines.append(f"- **{m.jd_skill}** (matched as `{m.matched_resume_skill}`): \"{m.evidence_quote}\"")
    else:
        lines.append("- None matched")

    lines.append("")
    lines.append("### Missing Must-Have Skills")
    if report.missing_must_have_skills:
        for skill in report.missing_must_have_skills:
            lines.append(f"- {skill}")
    else:
        lines.append("- None (all must-have skills matched)")

    lines.append("")
    lines.append("### Matched Nice-to-Have Skills")
    if report.matched_nice_to_have_skills:
        for m in report.matched_nice_to_have_skills:
            lines.append(f"- **{m.jd_skill}** (matched as `{m.matched_resume_skill}`): \"{m.evidence_quote}\"")
    else:
        lines.append("- None matched")

    lines.extend([
        "",
        "## 4. Experience Relevance Audit",
        f"**Relevant Experience Score:** {match.relevant_experience_score:.1f}/10.0 — {match.relevant_experience_justification}",
        "",
        audit.audit_summary,
        "",
        "### Relevant Roles",
    ])
    if audit.relevant_roles:
        for role in audit.relevant_roles:
            lines.append(f"- {role}")
    else:
        lines.append("- No directly relevant roles identified")

    lines.append("")
    lines.append("### Irrelevant / Non-Domain Roles (Excluded from Relevant Tenure)")
    if audit.irrelevant_roles:
        for role in audit.irrelevant_roles:
            lines.append(f"- {role}")
    else:
        lines.append("- None")

    if audit.irrelevant_experience_notes:
        lines.append("")
        lines.append("**Auditor Notes:**")
        for note in audit.irrelevant_experience_notes:
            lines.append(f"- {note}")

    lines.extend([
        "",
        "## 5. Missing Information & Red Flags Checklist",
    ])
    if report.missing_info_and_red_flags:
        for flag in report.missing_info_and_red_flags:
            lines.append(f"- [!] {flag}")
    else:
        lines.append("- No missing fields or red flags detected.")

    lines.extend([
        "",
        "## 6. Recommended Interview Questions",
    ])
    for idx, q in enumerate(report.recommended_interview_questions, start=1):
        lines.append(f"{idx}. {q}")

    return "\n".join(lines).strip()


async def generate_evaluation_report(
    profile: CandidateProfile,
    match: SkillMatchResult,
    rank: RankResult,
    jd: JobRequirements,
    llm: GeminiStructuredClient,
) -> EvaluationReport:
    """Generate a structured JSON + Markdown EvaluationReport for one candidate."""
    relevant_roles = [
        _format_role_line(e.title, e.company, e.start_date, e.end_date, e.duration_months)
        for e in profile.experience
        if e.is_relevant_to_domain
    ]
    irrelevant_roles = [
        _format_role_line(e.title, e.company, e.start_date, e.end_date, e.duration_months)
        for e in profile.experience
        if not e.is_relevant_to_domain
    ]

    verified_summary = _build_verified_summary(profile, match)
    red_flags = _build_red_flags(profile, match, rank)

    prompt = (
        f"TARGET ROLE: {jd.job_title} ({jd.domain})\n\n"
        f"RANK RESULT:\n{rank.model_dump_json(indent=2)}\n\n"
        f"SKILL MATCH RESULT:\n{match.model_dump_json(indent=2)}\n\n"
        f"CANDIDATE PROFILE:\n{profile.model_dump_json(indent=2)}\n\n"
        "Write a concise, strictly factual executive_verdict, experience_audit_summary, "
        "and 3-5 targeted recommended_interview_questions."
    )

    synthesis = await llm.generate_structured(
        prompt=prompt,
        system_instruction=REPORT_SYSTEM_PROMPT,
        response_schema=ReportSynthesisLLMOutput,
        temperature=0.1,
    )

    report = EvaluationReport(
        candidate_id=profile.candidate_id,
        full_name=profile.full_name,
        rank=rank.rank,
        fit_percentage=rank.fit_percentage,
        tier=rank.tier,
        executive_verdict=synthesis.executive_verdict,
        verified_candidate_summary=verified_summary,
        matched_must_have_skills=match.matched_must_have_skills,
        matched_nice_to_have_skills=match.matched_nice_to_have_skills,
        missing_must_have_skills=match.missing_must_have_skills,
        experience_relevance_audit=ExperienceRelevanceAudit(
            relevant_roles=relevant_roles,
            irrelevant_roles=irrelevant_roles,
            irrelevant_experience_notes=match.irrelevant_experience_notes,
            audit_summary=synthesis.experience_audit_summary,
        ),
        missing_info_and_red_flags=red_flags,
        recommended_interview_questions=synthesis.recommended_interview_questions,
    )
    report.markdown_report = render_markdown_report(report, match, jd)
    return report


EMAIL_SYSTEM_PROMPT = """You are an HR Communications Assistant drafting a grounded email to a job applicant.

STRICT RULES:
1. Rely EXCLUSIVELY on the verified CandidateProfile, SkillMatchResult, and RankResult. NEVER invent experience, projects, or skills.
2. Do NOT expose internal numeric scoring formulas or penalties in the email.
3. Tone by email_type:
   - Interview Outreach: Warm, specific invitation referencing 2-3 verified strengths/skills from matched_must_have_skills or relevant roles.
   - Constructive Feedback: Encouraging, respectful note highlighting verified strengths AND specific missing_must_have_skills to strengthen for future fit.
   - Respectful Rejection: Courteous, concise rejection thanking the candidate for applying to the target role without fabricating details.
4. If full_name is 'Not Provided', address as 'Candidate'."""


async def generate_candidate_email(
    profile: CandidateProfile,
    match: SkillMatchResult,
    rank: RankResult,
    jd: JobRequirements,
    llm: GeminiStructuredClient,
    email_mode: str = "Auto",
) -> CandidateEmailDraft:
    """Draft an on-demand outreach, feedback, or rejection email for one candidate (1 LLM call)."""
    if email_mode == "Auto":
        if rank.tier == "Strong Fit":
            chosen_type = "Interview Outreach"
        elif rank.tier == "Moderate Fit":
            chosen_type = "Constructive Feedback"
        else:
            chosen_type = "Respectful Rejection"
    else:
        chosen_type = email_mode

    prompt = (
        f"TARGET ROLE: {jd.job_title}\n"
        f"REQUESTED EMAIL TYPE: {chosen_type}\n"
        f"CANDIDATE TIER: {rank.tier}\n\n"
        f"VERIFIED MATCHED MUST-HAVE SKILLS:\n{[m.model_dump() for m in match.matched_must_have_skills]}\n\n"
        f"MISSING MUST-HAVE SKILLS:\n{match.missing_must_have_skills}\n\n"
        f"CANDIDATE SUMMARY:\n"
        f"Name: {profile.full_name}\n"
        f"Verified Relevant Years: {match.verified_relevant_years_for_jd}\n"
        f"Relevant Roles: {[f'{e.title} at {e.company}' for e in profile.experience if e.is_relevant_to_domain]}\n\n"
        "Generate a polished, hallucination-free CandidateEmailDraft."
    )

    return await llm.generate_structured(
        prompt=prompt,
        system_instruction=EMAIL_SYSTEM_PROMPT,
        response_schema=CandidateEmailDraft,
        temperature=0.2,
    )
