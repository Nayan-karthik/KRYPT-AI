"""Pydantic schemas for the multi-agent Resume Screening & Evaluation System."""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Agent 1: Resume Extraction Schemas
# ---------------------------------------------------------------------------

class ExperienceItem(BaseModel):
    """Single work experience entry extracted from a resume."""

    title: str = Field(description="Job title exactly as stated in the resume.")
    company: str = Field(description="Employer or organization name, or 'Not Provided'.")
    start_date: Optional[str] = Field(
        default=None, description="Start date string if stated, else null."
    )
    end_date: Optional[str] = Field(
        default=None, description="End date string or 'Present' if stated, else null."
    )
    duration_months: int = Field(
        default=0,
        ge=0,
        description="Estimated duration in months based strictly on stated dates (0 if dates missing).",
    )
    responsibilities: List[str] = Field(
        default_factory=list,
        description="Key responsibilities and achievements explicitly listed for this role.",
    )
    is_relevant_to_domain: bool = Field(
        default=False,
        description="True only if this role is directly relevant to software/data/cloud/AI engineering.",
    )


class EducationItem(BaseModel):
    """Single education entry extracted from a resume."""

    degree: str = Field(description="Degree or diploma name.")
    institution: str = Field(description="University, college, or school name.")
    graduation_year: Optional[str] = Field(
        default=None, description="Graduation year if explicitly stated, else null."
    )
    gpa_or_grade: Optional[str] = Field(
        default=None, description="GPA, percentage, or honors if stated, else null."
    )


class ProjectItem(BaseModel):
    """Project entry extracted from a resume."""

    name: str = Field(description="Project name or title.")
    description: str = Field(description="Brief factual summary of what was built.")
    technologies: List[str] = Field(
        default_factory=list,
        description="Technologies explicitly mentioned in this project.",
    )


class ExtractedResumeSchema(BaseModel):
    """Structured LLM output schema for Agent 1 (Resume Extraction)."""

    full_name: str = Field(
        default="Not Provided",
        description="Candidate full name, or 'Not Provided' if absent.",
    )
    email: Optional[str] = Field(
        default=None, description="Email address if present, else null."
    )
    phone: Optional[str] = Field(
        default=None, description="Phone number if present, else null."
    )
    location: Optional[str] = Field(
        default=None, description="City/State/Country if present, else null."
    )
    total_relevant_years_experience: float = Field(
        default=0.0,
        ge=0.0,
        description="Total years of domain-relevant professional experience.",
    )
    total_overall_years_experience: float = Field(
        default=0.0,
        ge=0.0,
        description="Total years of all work experience combined (including non-technical/unrelated).",
    )
    skills: List[str] = Field(
        default_factory=list,
        description=(
            "Normalized list of technical/domain skills EXPLICITLY present in the resume. "
            "Do NOT infer or hallucinate unstated skills."
        ),
    )
    experience: List[ExperienceItem] = Field(default_factory=list)
    education: List[EducationItem] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    projects: List[ProjectItem] = Field(default_factory=list)
    missing_fields: List[str] = Field(
        default_factory=list,
        description=(
            "Standard expected resume fields that are absent or incomplete, e.g., "
            "'email', 'phone', 'education', 'work_experience', 'graduation_year', "
            "'quantified_impact', 'certifications', 'skills_section', 'employment_dates'."
        ),
    )
    extraction_warnings: List[str] = Field(
        default_factory=list,
        description="Flags for ambiguous dates, employment gaps, missing dates, or unverified claims.",
    )


class CandidateProfile(ExtractedResumeSchema):
    """Full cached candidate profile including deterministic ID and source metadata."""

    candidate_id: str
    source_filename: str = ""
    content_hash: str = ""


# ---------------------------------------------------------------------------
# Job Description & Weight Configuration Schemas
# ---------------------------------------------------------------------------

class CategoryWeights(BaseModel):
    """Scoring weights across evaluation categories (normalized automatically)."""

    must_have_skills: float = Field(default=0.45, ge=0.0)
    relevant_experience: float = Field(default=0.30, ge=0.0)
    nice_to_have_skills: float = Field(default=0.15, ge=0.0)
    education_and_certs: float = Field(default=0.10, ge=0.0)

    def normalized(self) -> "CategoryWeights":
        """Return a copy whose four weights sum to 1.0 (falls back to defaults if all zero)."""
        total = (
            self.must_have_skills
            + self.relevant_experience
            + self.nice_to_have_skills
            + self.education_and_certs
        )
        if total <= 0:
            return CategoryWeights()
        return CategoryWeights(
            must_have_skills=self.must_have_skills / total,
            relevant_experience=self.relevant_experience / total,
            nice_to_have_skills=self.nice_to_have_skills / total,
            education_and_certs=self.education_and_certs / total,
        )


class ExtractedJDSchema(BaseModel):
    """Structured LLM output schema for extracting requirements from raw JD text."""

    job_title: str = Field(description="Role title from the job description.")
    domain: str = Field(
        description="Primary technical domain (e.g., 'Backend Python & Cloud Engineering')."
    )
    summary: str = Field(description="Concise 1-2 sentence role summary.")
    must_have_skills: List[str] = Field(
        default_factory=list,
        description="Mandatory / required technical skills explicitly requested in the JD.",
    )
    nice_to_have_skills: List[str] = Field(
        default_factory=list,
        description="Preferred / bonus / nice-to-have skills mentioned in the JD.",
    )
    min_years_relevant_experience: float = Field(
        default=0.0,
        ge=0.0,
        description="Minimum years of relevant experience required (0.0 if not stated).",
    )
    required_education: Optional[str] = Field(
        default=None,
        description="Minimum required degree/field if stated, else null.",
    )
    required_certifications: List[str] = Field(
        default_factory=list,
        description="Mandatory certifications if explicitly required, else empty list.",
    )


class JobRequirements(ExtractedJDSchema):
    """Active job requirements combining extracted JD fields and live UI weights."""

    weights: CategoryWeights = Field(default_factory=CategoryWeights)


# ---------------------------------------------------------------------------
# Agent 2: Skill & Requirement Matching Schemas
# ---------------------------------------------------------------------------

class MatchedSkill(BaseModel):
    """A matched JD skill paired with its resume skill name and verbatim quote."""

    jd_skill: str = Field(description="The skill name from the Job Requirements.")
    matched_resume_skill: str = Field(
        description="The matching skill or equivalent found in the candidate's profile."
    )
    evidence_quote: str = Field(
        description="Verbatim quote or exact snippet from the candidate profile proving the skill."
    )


class SkillMatchLLMOutput(BaseModel):
    """Structured LLM output schema for Agent 2 (Job Requirement & Skill Matcher)."""

    matched_must_have_skills: List[MatchedSkill] = Field(default_factory=list)
    matched_nice_to_have_skills: List[MatchedSkill] = Field(default_factory=list)
    missing_must_have_skills: List[str] = Field(default_factory=list)
    irrelevant_experience_notes: List[str] = Field(
        default_factory=list,
        description=(
            "Explicit notes identifying non-relevant roles (e.g., retail, hospitality, "
            "unrelated civil engineering, off-domain internships) excluded from relevant experience."
        ),
    )
    verified_relevant_years_for_jd: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Years of experience strictly relevant to THIS job description, excluding "
            "irrelevant roles."
        ),
    )
    must_have_skills_score: float = Field(ge=0.0, le=10.0)
    must_have_skills_justification: str
    nice_to_have_skills_score: float = Field(ge=0.0, le=10.0)
    nice_to_have_skills_justification: str
    relevant_experience_score: float = Field(ge=0.0, le=10.0)
    relevant_experience_justification: str
    education_and_certs_score: float = Field(ge=0.0, le=10.0)
    education_and_certs_justification: str
    missing_jd_criteria: List[str] = Field(
        default_factory=list,
        description=(
            "Mandatory JD criteria missing from the candidate profile "
            "(e.g., 'Minimum 4.0 relevant years (has 1.0)', 'Required Bachelor degree')."
        ),
    )

    @field_validator(
        "must_have_skills_score",
        "nice_to_have_skills_score",
        "relevant_experience_score",
        "education_and_certs_score",
    )
    @classmethod
    def _clamp_score(cls, value: float) -> float:
        return round(max(0.0, min(10.0, float(value))), 2)


class SkillMatchResult(SkillMatchLLMOutput):
    """Full Agent 2 result enriched with deterministic Precision & Recall metrics."""

    candidate_id: str
    skill_precision: float = Field(default=0.0, ge=0.0, le=1.0)
    skill_recall: float = Field(default=0.0, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Agent 3: Deterministic Ranking Schema
# ---------------------------------------------------------------------------

FitTier = Literal["Strong Fit", "Moderate Fit", "Weak Fit"]


class RankResult(BaseModel):
    """Deterministic ranking and weighted fit score produced by Agent 3."""

    candidate_id: str
    full_name: str
    rank: int = Field(ge=1)
    previous_rank: Optional[int] = None
    rank_delta: Optional[int] = None
    rank_delta_display: str = "—"
    raw_weighted_score: float = Field(ge=0.0, le=100.0)
    penalty_applied: float = Field(ge=0.0)
    penalty_reasons: List[str] = Field(default_factory=list)
    fit_percentage: float = Field(ge=0.0, le=100.0)
    tier: FitTier
    must_have_skills_score: float
    relevant_experience_score: float
    nice_to_have_skills_score: float
    education_and_certs_score: float
    skill_precision: float
    skill_recall: float
    missing_info_flags: List[str] = Field(default_factory=list)
    missing_jd_criteria: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Agent 4: Evaluation Report Schemas
# ---------------------------------------------------------------------------

class ReportSynthesisLLMOutput(BaseModel):
    """Strictly grounded narrative synthesis generated by Agent 4."""

    executive_verdict: str = Field(
        description="2-3 sentence grounded executive verdict referencing fit %, strengths, and key gaps."
    )
    experience_audit_summary: str = Field(
        description="2-3 sentence audit contrasting relevant vs. irrelevant roles."
    )
    recommended_interview_questions: List[str] = Field(
        default_factory=list,
        description="3-5 targeted interview questions probing missing skills, gaps, or unverified claims.",
    )


class VerifiedCandidateSummary(BaseModel):
    """Factual candidate snapshot where absent fields explicitly read 'Not Provided'."""

    full_name: str
    email: str
    phone: str
    location: str
    education_summary: str
    certifications_summary: str
    verified_relevant_years: float
    total_overall_years: float


class ExperienceRelevanceAudit(BaseModel):
    """Separation of relevant vs. irrelevant roles for auditability."""

    relevant_roles: List[str] = Field(default_factory=list)
    irrelevant_roles: List[str] = Field(default_factory=list)
    irrelevant_experience_notes: List[str] = Field(default_factory=list)
    audit_summary: str


class EvaluationReport(BaseModel):
    """Complete hallucination-free evaluation report in JSON and Markdown."""

    candidate_id: str
    full_name: str
    rank: int
    fit_percentage: float
    tier: str
    executive_verdict: str
    verified_candidate_summary: VerifiedCandidateSummary
    matched_must_have_skills: List[MatchedSkill] = Field(default_factory=list)
    matched_nice_to_have_skills: List[MatchedSkill] = Field(default_factory=list)
    missing_must_have_skills: List[str] = Field(default_factory=list)
    experience_relevance_audit: ExperienceRelevanceAudit
    missing_info_and_red_flags: List[str] = Field(default_factory=list)
    recommended_interview_questions: List[str] = Field(default_factory=list)
    markdown_report: str = ""


class CandidateEmailDraft(BaseModel):
    """On-demand grounded candidate outreach or feedback email draft."""

    email_type: Literal["Interview Outreach", "Constructive Feedback", "Respectful Rejection"]
    subject: str = Field(description="Concise, professional email subject line.")
    body: str = Field(
        description=(
            "Complete email body strictly grounded in verified candidate profile & match facts. "
            "Never invent projects, skills, or companies."
        )
    )
