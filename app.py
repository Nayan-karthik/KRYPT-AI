"""KRYPT — Multi-Agent Resume Screening & Candidate Evaluation."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import altair as alt
import pandas as pd
import streamlit as st

from analytics import (
    analyze_authenticity_and_timeline,
    build_skill_coverage_matrix,
    build_talent_matrix_rows,
    compute_score_attribution,
    display_candidate_name,
    find_complementary_pairs,
    per_skill_sensitivity_table,
    redact_markdown_report,
    simulate_what_if_skills,
)
from config import (
    ENV_FILE,
    MissingAPIKeyError,
    SAMPLE_DATA_DIR,
    SAMPLE_RESUMES_DIR,
    get_gemini_api_key,
)
from generate_sample_data import JD_INITIAL, JD_UPDATED, generate_all
from models import CategoryWeights, JobRequirements
from parsers import SUPPORTED_EXTENSIONS, ResumeDocument, load_jd_text, load_resume_document
from pipeline import ScreeningPipeline, ScreeningResult

st.set_page_config(
    page_title="KRYPT",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal CSS: hide Streamlit chrome and give breathing room without fighting native widgets
st.markdown(
    """
    <style>
    :root {color-scheme: light !important;}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .block-container {padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1280px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _split_csv_items(raw: str) -> List[str]:
    tokens = []
    seen = set()
    for part in raw.replace("\n", ",").split(","):
        clean = part.strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            tokens.append(clean)
    return tokens


def _load_sample_resume_documents() -> List[ResumeDocument]:
    if not SAMPLE_RESUMES_DIR.exists() or not any(SAMPLE_RESUMES_DIR.iterdir()):
        generate_all(create_pdfs=True)
    by_stem: Dict[str, Path] = {}
    for p in sorted(SAMPLE_RESUMES_DIR.iterdir()):
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if p.stem not in by_stem or p.suffix.lower() == ".pdf":
            by_stem[p.stem] = p
    return [load_resume_document(p) for p in sorted(by_stem.values())]


def _build_leaderboard_df(result: ScreeningResult, blind_mode: bool = False) -> pd.DataFrame:
    rows = []
    for r in result.rankings:
        rows.append(
            {
                "Rank": f"#{r.rank}",
                "Delta": r.rank_delta_display,
                "Candidate": display_candidate_name(r.rank, r.full_name, blind_mode),
                "Fit %": round(r.fit_percentage, 1),
                "Tier": r.tier,
                "Must-Have": round(r.must_have_skills_score, 1),
                "Rel. Exp": round(r.relevant_experience_score, 1),
                "Recall": f"{r.skill_recall * 100:.0f}%",
                "Precision": f"{r.skill_precision * 100:.0f}%",
                "Penalty": f"-{r.penalty_applied:.1f}%" if r.penalty_applied > 0 else "0.0%",
                "Missing Info": ", ".join(r.missing_info_flags) if r.missing_info_flags else "—",
            }
        )
    return pd.DataFrame(rows)


def _export_csv_bytes(result: ScreeningResult) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Rank",
        "Rank Delta",
        "Candidate ID",
        "Full Name",
        "Fit Percentage",
        "Tier",
        "Raw Weighted Score",
        "Penalty Applied",
        "Must-Have Score",
        "Relevant Exp Score",
        "Nice-to-Have Score",
        "Education/Certs Score",
        "Skill Recall",
        "Skill Precision",
        "Missing Info Flags",
        "Missing JD Criteria",
    ])
    for r in result.rankings:
        writer.writerow([
            r.rank,
            r.rank_delta_display,
            r.candidate_id,
            r.full_name,
            r.fit_percentage,
            r.tier,
            r.raw_weighted_score,
            r.penalty_applied,
            r.must_have_skills_score,
            r.relevant_experience_score,
            r.nice_to_have_skills_score,
            r.education_and_certs_score,
            r.skill_recall,
            r.skill_precision,
            "; ".join(r.missing_info_flags),
            "; ".join(r.missing_jd_criteria),
        ])
    return buf.getvalue().encode("utf-8")


def _export_json_bytes(result: ScreeningResult) -> bytes:
    payload = {
        "job_requirements": result.jd.model_dump(),
        "cache_hits": result.cache_hits,
        "cache_misses": result.cache_misses,
        "elapsed_seconds": result.elapsed_seconds,
        "rankings": [r.model_dump() for r in result.rankings],
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def _export_reports_zip_bytes(result: ScreeningResult) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("leaderboard.csv", _export_csv_bytes(result))
        zf.writestr("leaderboard.json", _export_json_bytes(result))
        for r in result.rankings:
            rep = result.reports[r.candidate_id]
            safe_name = "".join(
                c if c.isalnum() or c in ("-", "_") else "_" for c in r.full_name.lower()
            ).strip("_") or r.candidate_id
            stem = f"reports/{r.rank:02d}_{safe_name}"
            zf.writestr(f"{stem}.md", rep.markdown_report)
            zf.writestr(f"{stem}.json", rep.model_dump_json(indent=2))
    return buf.getvalue()


def _sync_rerank_widget_keys(jd: JobRequirements) -> None:
    w = jd.weights.normalized()
    st.session_state["sim_title"] = jd.job_title
    st.session_state["sim_min_exp"] = float(jd.min_years_relevant_experience)
    st.session_state["sim_must"] = ", ".join(jd.must_have_skills)
    st.session_state["sim_nice"] = ", ".join(jd.nice_to_have_skills)
    st.session_state["tab2_rerank_w_must"] = int(round(w.must_have_skills * 100))
    st.session_state["tab2_rerank_w_exp"] = int(round(w.relevant_experience * 100))
    st.session_state["tab2_rerank_w_nice"] = int(round(w.nice_to_have_skills * 100))
    st.session_state["tab2_rerank_w_edu"] = int(round(w.education_and_certs * 100))


def _init_session_state() -> None:
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = ScreeningPipeline()
    if "jd_text" not in st.session_state:
        initial_path = SAMPLE_DATA_DIR / "jd_initial.txt"
        st.session_state.jd_text = (
            initial_path.read_text(encoding="utf-8") if initial_path.exists() else JD_INITIAL.strip()
        )
    if "jd_req" not in st.session_state:
        st.session_state.jd_req = JobRequirements(
            job_title="Senior Backend Python & Cloud Engineer",
            domain="Backend Systems & Cloud Infrastructure",
            summary="Design scalable Python microservices, data pipelines, and resilient AWS APIs.",
            must_have_skills=[
                "Python",
                "FastAPI",
                "PostgreSQL",
                "Docker",
                "AWS",
                "REST APIs",
                "CI/CD",
                "pytest",
            ],
            nice_to_have_skills=["Kubernetes", "Redis", "Terraform", "Kafka", "Microservices"],
            min_years_relevant_experience=4.0,
            required_education="Bachelor's degree in Computer Science or related field",
            required_certifications=[],
        )
    if "resume_docs" not in st.session_state:
        st.session_state.resume_docs = []
    if "screening_result" not in st.session_state:
        st.session_state.screening_result = None
    if "previous_result" not in st.session_state:
        st.session_state.previous_result = None
    if "last_jd_upload_sig" not in st.session_state:
        st.session_state.last_jd_upload_sig = None
    if "last_resume_upload_sig" not in st.session_state:
        st.session_state.last_resume_upload_sig = None
    if "email_drafts" not in st.session_state:
        st.session_state.email_drafts = {}


def _render_weight_sliders(prefix: str, current: CategoryWeights) -> CategoryWeights:
    st.markdown("**Scoring Weights**")
    c1, c2, c3, c4 = st.columns(4)
    w_must = c1.slider(
        "Must-Have Skills",
        min_value=0,
        max_value=100,
        value=int(round(current.must_have_skills * 100)),
        key=f"{prefix}_w_must",
    )
    w_exp = c2.slider(
        "Relevant Experience",
        min_value=0,
        max_value=100,
        value=int(round(current.relevant_experience * 100)),
        key=f"{prefix}_w_exp",
    )
    w_nice = c3.slider(
        "Nice-to-Have Skills",
        min_value=0,
        max_value=100,
        value=int(round(current.nice_to_have_skills * 100)),
        key=f"{prefix}_w_nice",
    )
    w_edu = c4.slider(
        "Education & Certs",
        min_value=0,
        max_value=100,
        value=int(round(current.education_and_certs * 100)),
        key=f"{prefix}_w_edu",
    )

    weights = CategoryWeights(
        must_have_skills=float(w_must),
        relevant_experience=float(w_exp),
        nice_to_have_skills=float(w_nice),
        education_and_certs=float(w_edu),
    ).normalized()

    st.caption(
        f"Normalized: Must-Have {weights.must_have_skills * 100:.0f}% · "
        f"Experience {weights.relevant_experience * 100:.0f}% · "
        f"Nice-to-Have {weights.nice_to_have_skills * 100:.0f}% · "
        f"Education {weights.education_and_certs * 100:.0f}%"
    )
    return weights


# ---------------------------------------------------------------------------
# App Shell
# ---------------------------------------------------------------------------

_init_session_state()
pipeline: ScreeningPipeline = st.session_state.pipeline

with st.sidebar:
    st.subheader("KRYPT")
    try:
        key_val = get_gemini_api_key()
        masked = f"{key_val[:5]}...{key_val[-4:]}" if len(key_val) > 10 else "configured"
        st.caption(f"API Key: Connected (`{masked}`)")
    except MissingAPIKeyError:
        st.error(f"Missing GEMINI_API_KEY in {ENV_FILE}")

    blind_mode = st.toggle(
        "Blind Screening Mode",
        value=False,
        help="Hide candidate names, emails, phones, locations, and institutions.",
    )

    st.divider()
    disk_cached = pipeline.cache.count_disk_entries()
    st.metric("Cached Profiles", disk_cached)
    if st.button("Clear Cache", use_container_width=True):
        removed = pipeline.cache.clear()
        st.toast(f"Cleared {removed} cached profile(s).")
        st.rerun()

active_res: Optional[ScreeningResult] = st.session_state.screening_result
active_role = active_res.jd.job_title if active_res else st.session_state.jd_req.job_title

st.title("KRYPT")
st.caption(f"Resume Screening & Candidate Evaluation · Active Role: **{active_role}**")

tab1, tab2, tab3, tab4 = st.tabs([
    "Upload & Screen",
    "Leaderboard",
    "Evaluation Reports",
    "Analytics",
])

# ---------------------------------------------------------------------------
# TAB 1: Upload & Screen
# ---------------------------------------------------------------------------
with tab1:
    left_col, right_col = st.columns([1.15, 0.85], gap="large")

    with left_col:
        st.subheader("Job Description")
        b1, b2 = st.columns(2)
        if b1.button("Load Backend Python JD", use_container_width=True):
            p = SAMPLE_DATA_DIR / "jd_initial.txt"
            st.session_state.jd_text = p.read_text(encoding="utf-8") if p.exists() else JD_INITIAL.strip()
            st.rerun()
        if b2.button("Load GenAI / K8s JD", use_container_width=True):
            p = SAMPLE_DATA_DIR / "jd_updated.txt"
            st.session_state.jd_text = p.read_text(encoding="utf-8") if p.exists() else JD_UPDATED.strip()
            st.rerun()

        jd_upload = st.file_uploader(
            "Upload JD (.txt, .pdf, .docx)",
            type=["txt", "pdf", "docx"],
            key="jd_file_uploader",
        )
        if jd_upload is not None:
            jd_sig = (jd_upload.name, jd_upload.size)
            if jd_sig != st.session_state.last_jd_upload_sig:
                try:
                    st.session_state.jd_text = load_jd_text((jd_upload.name, jd_upload.getvalue()))
                    st.session_state.last_jd_upload_sig = jd_sig
                except Exception as exc:
                    st.error(f"Could not read '{jd_upload.name}': {exc}")

        jd_text_input = st.text_area(
            "Job Description Text",
            value=st.session_state.jd_text,
            height=220,
            label_visibility="collapsed",
        )
        st.session_state.jd_text = jd_text_input

        if st.button("Extract Requirements from JD", use_container_width=True):
            try:
                with st.spinner("Extracting requirements..."):
                    extracted_jd = pipeline.parse_jd(st.session_state.jd_text)
                    extracted_jd.weights = st.session_state.jd_req.weights
                    st.session_state.jd_req = extracted_jd
                    _sync_rerank_widget_keys(extracted_jd)
                st.toast("Requirements extracted.")
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to parse JD: {exc}")

    with right_col:
        st.subheader("Active Criteria")
        jd_req: JobRequirements = st.session_state.jd_req
        w_norm = jd_req.weights.normalized()

        with st.container(border=True):
            st.markdown(f"**{jd_req.job_title}**  \n{jd_req.domain}")
            st.caption(
                f"Min Relevant Experience: {jd_req.min_years_relevant_experience:.1f} yrs · "
                f"Education: {jd_req.required_education or 'Not specified'}"
            )
            st.markdown("**Must-Have:** " + (", ".join(jd_req.must_have_skills) or "None"))
            st.markdown("**Nice-to-Have:** " + (", ".join(jd_req.nice_to_have_skills) or "None"))
            st.caption(
                f"Weights: Must-Have {w_norm.must_have_skills * 100:.0f}% · "
                f"Exp {w_norm.relevant_experience * 100:.0f}% · "
                f"Nice-to-Have {w_norm.nice_to_have_skills * 100:.0f}% · "
                f"Edu {w_norm.education_and_certs * 100:.0f}%"
            )

        with st.expander("Edit Criteria & Weights Pre-Run", expanded=False):
            c1, c2 = st.columns(2)
            job_title = c1.text_input("Job Title", value=jd_req.job_title)
            domain = c2.text_input("Domain", value=jd_req.domain)
            must_have_str = st.text_area(
                "Must-Have Skills (comma-separated)",
                value=", ".join(jd_req.must_have_skills),
                height=75,
            )
            nice_have_str = st.text_area(
                "Nice-to-Have Skills (comma-separated)",
                value=", ".join(jd_req.nice_to_have_skills),
                height=65,
            )
            e1, e2 = st.columns([0.4, 0.6])
            min_years = e1.number_input(
                "Min Relevant Years",
                min_value=0.0,
                max_value=25.0,
                step=0.5,
                value=float(jd_req.min_years_relevant_experience),
            )
            req_edu = e2.text_input("Required Education", value=jd_req.required_education or "")
            req_certs_str = st.text_input(
                "Mandatory Certifications",
                value=", ".join(jd_req.required_certifications),
            )
            weights = _render_weight_sliders("tab1", jd_req.weights)

            st.session_state.jd_req = JobRequirements(
                job_title=job_title.strip() or "Target Role",
                domain=domain.strip() or "Engineering",
                summary=jd_req.summary,
                must_have_skills=_split_csv_items(must_have_str),
                nice_to_have_skills=_split_csv_items(nice_have_str),
                min_years_relevant_experience=float(min_years),
                required_education=req_edu.strip() or None,
                required_certifications=_split_csv_items(req_certs_str),
                weights=weights,
            )

    st.divider()
    st.subheader("Resumes")
    up_col, sample_col = st.columns([1.45, 0.55])
    uploaded_resumes = up_col.file_uploader(
        "Upload Resumes (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if uploaded_resumes:
        upload_sig = tuple((uf.name, uf.size) for uf in uploaded_resumes)
        if upload_sig != st.session_state.last_resume_upload_sig:
            loaded_docs = []
            for uf in uploaded_resumes:
                try:
                    loaded_docs.append(load_resume_document((uf.name, uf.getvalue())))
                except Exception as exc:
                    st.warning(f"Skipped `{uf.name}`: {exc}")
            st.session_state.resume_docs = loaded_docs
            st.session_state.last_resume_upload_sig = upload_sig

    if sample_col.button("Load 15 Sample Resumes", use_container_width=True):
        st.session_state.resume_docs = _load_sample_resume_documents()
        st.toast(f"Loaded {len(st.session_state.resume_docs)} sample resumes.")

    docs: List[ResumeDocument] = st.session_state.resume_docs
    if docs:
        cached_count = sum(1 for d in docs if pipeline.cache.get(d.content_hash) is not None)
        uncached_count = len(docs) - cached_count
        st.caption(f"{len(docs)} resume(s) ready · {cached_count} cached · {uncached_count} new")
    else:
        st.caption("Upload PDF, DOCX, or TXT resumes, or load the 15 sample resumes.")

    if st.button("Run Screening", type="primary", use_container_width=True, disabled=not docs):
        progress_bar = st.progress(0.0, text="Starting pipeline...")
        try:
            prev_ranks = (
                st.session_state.screening_result.rank_map()
                if st.session_state.screening_result is not None
                else None
            )
            result = pipeline.screen(
                documents=docs,
                jd=st.session_state.jd_req,
                previous_rankings=prev_ranks,
                on_progress=lambda msg, pct: progress_bar.progress(pct, text=msg),
            )
            st.session_state.previous_result = st.session_state.screening_result
            st.session_state.screening_result = result
            st.success(
                f"Screened {len(result.rankings)} candidates in {result.elapsed_seconds:.1f}s "
                f"({result.cache_hits} cached, {result.cache_misses} extracted)."
            )
        except Exception as exc:
            st.error(f"Screening failed: {exc}")


# ---------------------------------------------------------------------------
# TAB 2: Leaderboard
# ---------------------------------------------------------------------------
with tab2:
    result: Optional[ScreeningResult] = st.session_state.screening_result
    if result is None:
        st.info("Run screening in **Upload & Screen** to view the leaderboard.")
    else:
        with st.expander("Tune Requirements & Rerank", expanded=False):
            p1, p2 = st.columns(2)
            if p1.button("Preset: GenAI / RAG + Kubernetes", use_container_width=True):
                path = SAMPLE_DATA_DIR / "jd_updated.txt"
                txt = path.read_text(encoding="utf-8") if path.exists() else JD_UPDATED.strip()
                try:
                    with st.spinner("Parsing preset JD..."):
                        parsed = pipeline.parse_jd(txt)
                        parsed.weights = st.session_state.jd_req.weights
                        st.session_state.jd_req = parsed
                        _sync_rerank_widget_keys(parsed)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to parse preset JD: {exc}")

            if p2.button("Preset: Backend Python & Cloud", use_container_width=True):
                path = SAMPLE_DATA_DIR / "jd_initial.txt"
                txt = path.read_text(encoding="utf-8") if path.exists() else JD_INITIAL.strip()
                try:
                    with st.spinner("Parsing preset JD..."):
                        parsed = pipeline.parse_jd(txt)
                        parsed.weights = CategoryWeights()
                        st.session_state.jd_req = parsed
                        _sync_rerank_widget_keys(parsed)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to parse preset JD: {exc}")

            cur_jd: JobRequirements = st.session_state.jd_req
            s1, s2 = st.columns(2)
            sim_title = s1.text_input("Role Title", value=cur_jd.job_title, key="sim_title")
            sim_min_exp = s2.number_input(
                "Min Relevant Years",
                min_value=0.0,
                max_value=25.0,
                step=0.5,
                value=float(cur_jd.min_years_relevant_experience),
                key="sim_min_exp",
            )
            sim_must = st.text_area(
                "Must-Have Skills",
                value=", ".join(cur_jd.must_have_skills),
                height=70,
                key="sim_must",
            )
            sim_nice = st.text_area(
                "Nice-to-Have Skills",
                value=", ".join(cur_jd.nice_to_have_skills),
                height=65,
                key="sim_nice",
            )
            sim_weights = _render_weight_sliders("tab2_rerank", cur_jd.weights)

            b_full, b_fast = st.columns(2)
            if b_full.button("Rerank Candidates", type="primary", use_container_width=True):
                updated_jd = JobRequirements(
                    job_title=sim_title.strip() or cur_jd.job_title,
                    domain=cur_jd.domain,
                    summary=cur_jd.summary,
                    must_have_skills=_split_csv_items(sim_must),
                    nice_to_have_skills=_split_csv_items(sim_nice),
                    min_years_relevant_experience=float(sim_min_exp),
                    required_education=cur_jd.required_education,
                    required_certifications=cur_jd.required_certifications,
                    weights=sim_weights,
                )
                st.session_state.jd_req = updated_jd
                progress_bar = st.progress(0.0, text="Reranking...")
                try:
                    new_result = pipeline.rerank(
                        profiles=list(result.profiles.values()),
                        jd=updated_jd,
                        previous_rankings=result.rank_map(),
                        on_progress=lambda msg, pct: progress_bar.progress(pct, text=msg),
                    )
                    st.session_state.previous_result = result
                    st.session_state.screening_result = new_result
                    result = new_result
                    st.toast(f"Reranked in {new_result.elapsed_seconds:.1f}s (0 re-extractions).")
                except Exception as exc:
                    st.error(f"Reranking failed: {exc}")

            if b_fast.button("Recalculate Weights (0 API Calls)", use_container_width=True):
                new_result = pipeline.reweight_only(result, sim_weights)
                st.session_state.jd_req = new_result.jd
                st.session_state.previous_result = result
                st.session_state.screening_result = new_result
                result = new_result
                st.toast(f"Updated in {new_result.elapsed_seconds * 1000:.1f} ms.")

        strong_cnt = sum(1 for r in result.rankings if r.tier == "Strong Fit")
        mod_cnt = sum(1 for r in result.rankings if r.tier == "Moderate Fit")
        weak_cnt = sum(1 for r in result.rankings if r.tier == "Weak Fit")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Candidates", len(result.rankings))
        k2.metric("Strong Fit (>=80%)", strong_cnt)
        k3.metric("Moderate Fit (60-79%)", mod_cnt)
        k4.metric("Weak Fit (<60%)", weak_cnt)
        k5.metric("Cache Hits / Misses", f"{result.cache_hits} / {result.cache_misses}")

        df = _build_leaderboard_df(result, blind_mode=blind_mode)
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Fit %": st.column_config.ProgressColumn(
                    "Fit %",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.1f%%",
                ),
            },
        )

        prev_res: Optional[ScreeningResult] = st.session_state.previous_result
        if prev_res is not None:
            with st.expander("Rank Delta Comparison", expanded=True):
                prev_scores = {r.candidate_id: r for r in prev_res.rankings}
                delta_rows = []
                for r in result.rankings:
                    prev_r = prev_scores.get(r.candidate_id)
                    delta_rows.append(
                        {
                            "New Rank": f"#{r.rank}",
                            "Delta": r.rank_delta_display,
                            "Prev Rank": f"#{prev_r.rank}" if prev_r else "—",
                            "Candidate": display_candidate_name(r.rank, r.full_name, blind_mode),
                            "Prev Fit %": f"{prev_r.fit_percentage:.1f}%" if prev_r else "—",
                            "New Fit %": f"{r.fit_percentage:.1f}%",
                            "Diff": f"{r.fit_percentage - prev_r.fit_percentage:+.1f}%" if prev_r else "—",
                            "Tier": r.tier,
                        }
                    )
                st.dataframe(pd.DataFrame(delta_rows), use_container_width=True, hide_index=True)

        e1, e2 = st.columns(2)
        e1.download_button(
            "Export CSV",
            data=_export_csv_bytes(result),
            file_name="krypt_leaderboard.csv",
            mime="text/csv",
            use_container_width=True,
        )
        e2.download_button(
            "Export JSON",
            data=_export_json_bytes(result),
            file_name="krypt_leaderboard.json",
            mime="application/json",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# TAB 3: Evaluation Reports
# ---------------------------------------------------------------------------
with tab3:
    result = st.session_state.screening_result
    if result is None:
        st.info("Run screening in **Upload & Screen** to view candidate reports.")
    else:
        top_left, top_right = st.columns([0.75, 0.25])
        options = [r.candidate_id for r in result.rankings]
        rank_lookup = {r.candidate_id: r for r in result.rankings}

        selected_id = top_left.selectbox(
            "Candidate",
            options=options,
            format_func=lambda cid: (
                f"#{rank_lookup[cid].rank} · "
                f"{display_candidate_name(rank_lookup[cid].rank, rank_lookup[cid].full_name, blind_mode)} "
                f"({rank_lookup[cid].fit_percentage:.1f}% · {rank_lookup[cid].tier})"
            ),
            label_visibility="collapsed",
        )
        top_right.download_button(
            "Export All (ZIP)",
            data=_export_reports_zip_bytes(result),
            file_name="krypt_reports.zip",
            mime="application/zip",
            use_container_width=True,
        )

        sel_rank = rank_lookup[selected_id]
        sel_profile = result.profiles[selected_id]
        sel_match = result.matches[selected_id]
        sel_report = result.reports[selected_id]

        rank_delta_metric = (
            f"{sel_rank.rank_delta:+d}"
            if sel_rank.rank_delta is not None and sel_rank.rank_delta != 0
            else None
        )
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Rank", f"#{sel_rank.rank}", delta=rank_delta_metric)
        m2.metric("Fit Score", f"{sel_rank.fit_percentage:.1f}%")
        m3.metric("Must-Have", f"{sel_rank.must_have_skills_score:.1f} / 10")
        m4.metric("Relevant Exp", f"{sel_match.verified_relevant_years_for_jd:.1f} yrs")
        m5.metric("Penalty", f"-{sel_rank.penalty_applied:.1f}%")

        col_report, col_json = st.columns([1.2, 0.8], gap="large")
        with col_report:
            rendered_md = redact_markdown_report(sel_report, sel_profile, blind_mode=blind_mode)
            st.markdown(rendered_md)

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Download Markdown",
                data=rendered_md.encode("utf-8"),
                file_name=f"{selected_id}_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
            dl2.download_button(
                "Download JSON",
                data=sel_report.model_dump_json(indent=2).encode("utf-8"),
                file_name=f"{selected_id}_report.json",
                mime="application/json",
                use_container_width=True,
            )

        with col_json:
            st.subheader("Diagnostics")
            with st.expander("Score Attribution", expanded=True):
                attr_df = pd.DataFrame(compute_score_attribution(sel_rank, result.jd))
                st.dataframe(attr_df, use_container_width=True, hide_index=True)

            with st.expander("Authenticity & Timeline", expanded=False):
                auth = analyze_authenticity_and_timeline(sel_profile)
                a1, a2, a3 = st.columns(3)
                a1.metric("Substantiated", f"{auth['substantiated_skills_pct']:.0f}%")
                a2.metric("Overlaps", len(auth["overlap_flags"]))
                a3.metric("Gaps", len(auth["gap_flags"]))
                if auth["unsubstantiated_skills"]:
                    st.warning("Unsubstantiated skills: " + ", ".join(auth["unsubstantiated_skills"]))
                for flag in auth["overlap_flags"] + auth["gap_flags"]:
                    st.warning(flag)
                if auth["timeline_rows"]:
                    tl_df = pd.DataFrame(auth["timeline_rows"])
                    tl_chart = (
                        alt.Chart(tl_df)
                        .mark_bar(cornerRadius=3)
                        .encode(
                            x=alt.X("_start_idx:Q", title="Timeline", axis=alt.Axis(labels=False, ticks=False)),
                            x2="_end_idx:Q",
                            y=alt.Y("Role:N", sort=alt.EncodingSortField(field="_start_idx", order="descending"), title=""),
                            color=alt.Color(
                                "Domain:N",
                                scale=alt.Scale(domain=["Relevant", "Non-Domain"], range=["#4F46E5", "#94A3B8"]),
                            ),
                            tooltip=["Role", "Start", "End", "Duration (Months)", "Domain"],
                        )
                        .properties(height=max(130, 34 * len(auth["timeline_rows"])))
                    )
                    st.altair_chart(tl_chart, use_container_width=True)

            with st.expander("What-If Skill Simulator", expanded=False):
                if not sel_match.missing_must_have_skills:
                    st.success("All must-have skills matched.")
                else:
                    sens_rows = per_skill_sensitivity_table(result, selected_id)
                    st.dataframe(pd.DataFrame(sens_rows), use_container_width=True, hide_index=True)
                    picked_sim = st.multiselect(
                        "Verify multiple skills together",
                        options=sel_match.missing_must_have_skills,
                        key=f"what_if_{selected_id}",
                    )
                    if picked_sim:
                        sim_out = simulate_what_if_skills(result, selected_id, picked_sim)
                        s_a, s_b = st.columns(2)
                        s_a.metric("Simulated Fit %", f"{sim_out['simulated_fit']:.1f}%", delta=f"{sim_out['fit_delta']:+.1f}%")
                        s_b.metric(
                            "Projected Rank",
                            f"#{sim_out['simulated_rank']}",
                            delta=f"+{sim_out['rank_improvement']}" if sim_out["rank_improvement"] > 0 else None,
                        )

            with st.expander("Outreach & Feedback Email", expanded=False):
                email_mode = st.selectbox(
                    "Type",
                    options=["Auto", "Interview Outreach", "Constructive Feedback", "Respectful Rejection"],
                    key=f"email_mode_{selected_id}",
                )
                draft_key = (selected_id, email_mode)
                if st.button("Draft Email (1 API Call)", key=f"draft_btn_{selected_id}", use_container_width=True):
                    try:
                        with st.spinner("Drafting email..."):
                            draft = pipeline.draft_candidate_email(
                                profile=sel_profile,
                                match=sel_match,
                                rank=sel_rank,
                                jd=result.jd,
                                email_mode=email_mode,
                            )
                        st.session_state.email_drafts[draft_key] = draft
                    except Exception as exc:
                        st.error(f"Could not draft email: {exc}")
                if draft_key in st.session_state.email_drafts:
                    draft = st.session_state.email_drafts[draft_key]
                    subj = st.text_input("Subject", value=draft.subject, key=f"subj_{selected_id}_{email_mode}")
                    body = st.text_area("Body", value=draft.body, height=180, key=f"body_{selected_id}_{email_mode}")
                    st.download_button(
                        "Download Draft (.txt)",
                        data=f"Subject: {subj}\n\n{body}".encode("utf-8"),
                        file_name=f"{selected_id}_email.txt",
                        mime="text/plain",
                    )

            with st.expander("Raw Profile & Match JSON", expanded=False):
                if blind_mode:
                    st.info("Blind Mode active — profile PII hidden.")
                else:
                    st.json(sel_profile.model_dump())
                st.json(sel_match.model_dump())


# ---------------------------------------------------------------------------
# TAB 4: Analytics
# ---------------------------------------------------------------------------
with tab4:
    result = st.session_state.screening_result
    if result is None:
        st.info("Run screening in **Upload & Screen** to view analytics.")
    else:
        matrix_df = pd.DataFrame(build_talent_matrix_rows(result, blind_mode=blind_mode))

        q_col, t_col = st.columns(2, gap="large")
        with q_col:
            st.subheader("Talent Quadrant")
            st.caption("Verified JD-relevant years vs. Fit %")
            tier_scale = alt.Scale(
                domain=["Strong Fit", "Moderate Fit", "Weak Fit"],
                range=["#10B981", "#F59E0B", "#EF4444"],
            )
            scatter = (
                alt.Chart(matrix_df)
                .mark_circle(size=140, opacity=0.88)
                .encode(
                    x=alt.X("Verified Relevant Years:Q", title="Relevant Years"),
                    y=alt.Y("Fit %:Q", scale=alt.Scale(domain=[0, 105]), title="Fit %"),
                    color=alt.Color("Tier:N", scale=tier_scale),
                    tooltip=["Rank", "Candidate", "Fit %", "Tier", "Verified Relevant Years", "Total Overall Years"],
                )
            )
            layers = [
                scatter,
                alt.Chart(pd.DataFrame({"y": [80.0]})).mark_rule(strokeDash=[5, 5], color="#10B981").encode(y="y:Q"),
                alt.Chart(pd.DataFrame({"y": [60.0]})).mark_rule(strokeDash=[4, 4], color="#F59E0B").encode(y="y:Q"),
            ]
            if result.jd.min_years_relevant_experience > 0:
                layers.append(
                    alt.Chart(pd.DataFrame({"x": [result.jd.min_years_relevant_experience]}))
                    .mark_rule(strokeDash=[5, 5], color="#4F46E5")
                    .encode(x="x:Q")
                )
            st.altair_chart(alt.layer(*layers).properties(height=320), use_container_width=True)

        with t_col:
            st.subheader("Tenure Audit")
            st.caption("Relevant years vs. filtered non-domain years")
            melted_tenure = matrix_df.melt(
                id_vars=["Candidate", "Rank"],
                value_vars=["Verified Relevant Years", "Filtered Non-Domain Years"],
                var_name="Type",
                value_name="Years",
            )
            tenure_chart = (
                alt.Chart(melted_tenure)
                .mark_bar()
                .encode(
                    y=alt.Y("Candidate:N", sort=alt.EncodingSortField(field="Rank", order="ascending"), title=""),
                    x=alt.X("Years:Q", title="Years"),
                    color=alt.Color(
                        "Type:N",
                        scale=alt.Scale(
                            domain=["Verified Relevant Years", "Filtered Non-Domain Years"],
                            range=["#4F46E5", "#CBD5E1"],
                        ),
                    ),
                    tooltip=["Candidate", "Type", "Years"],
                )
                .properties(height=320)
            )
            st.altair_chart(tenure_chart, use_container_width=True)

        st.divider()
        st.subheader("Skill Coverage Matrix")
        include_nice = st.checkbox("Include nice-to-have skills", value=False)
        cov_rows, target_skills = build_skill_coverage_matrix(
            result, blind_mode=blind_mode, include_nice_to_have=include_nice
        )
        if cov_rows and target_skills:
            cov_df = pd.DataFrame(cov_rows)
            melted_cov = cov_df.melt(
                id_vars=["Candidate", "Fit %"],
                value_vars=target_skills,
                var_name="Skill",
                value_name="Status",
            )
            heatmap = (
                alt.Chart(melted_cov)
                .mark_rect(stroke="#FFFFFF", strokeWidth=1.5)
                .encode(
                    x=alt.X("Skill:N", sort=target_skills, title=""),
                    y=alt.Y("Candidate:N", sort=None, title=""),
                    color=alt.Color(
                        "Status:N",
                        scale=alt.Scale(
                            domain=["Exact Match", "Synonym Match", "Missing"],
                            range=["#10B981", "#38BDF8", "#FEE2E2"],
                        ),
                    ),
                    tooltip=["Candidate", "Fit %", "Skill", "Status"],
                )
                .properties(height=max(250, 26 * len(cov_rows)))
            )
            st.altair_chart(heatmap, use_container_width=True)

        st.subheader("Complementary Pairs")
        pairs = find_complementary_pairs(result, blind_mode=blind_mode, top_k=3)
        if pairs:
            st.dataframe(pd.DataFrame(pairs), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Head-to-Head Comparison")
        all_cids = [r.candidate_id for r in result.rankings]
        rank_map = {r.candidate_id: r for r in result.rankings}
        default_picks = all_cids[: min(3, len(all_cids))]

        selected_cids = st.multiselect(
            "Select 2 or 3 candidates",
            options=all_cids,
            default=default_picks,
            max_selections=3,
            format_func=lambda cid: (
                f"#{rank_map[cid].rank} {display_candidate_name(rank_map[cid].rank, rank_map[cid].full_name, blind_mode)} "
                f"({rank_map[cid].fit_percentage:.1f}%)"
            ),
        )
        if len(selected_cids) >= 2:
            sub_rows = []
            for cid in selected_cids:
                r = rank_map[cid]
                cname = f"#{r.rank} {display_candidate_name(r.rank, r.full_name, blind_mode)}"
                for cat, val in [
                    ("Must-Have", r.must_have_skills_score),
                    ("Relevant Exp", r.relevant_experience_score),
                    ("Nice-to-Have", r.nice_to_have_skills_score),
                    ("Education", r.education_and_certs_score),
                ]:
                    sub_rows.append({"Candidate": cname, "Category": cat, "Score": val})

            comp_chart = (
                alt.Chart(pd.DataFrame(sub_rows))
                .mark_bar()
                .encode(
                    x=alt.X("Category:N", title=""),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 10])),
                    xOffset="Candidate:N",
                    color="Candidate:N",
                    tooltip=["Candidate", "Category", "Score"],
                )
                .properties(height=260)
            )
            st.altair_chart(comp_chart, use_container_width=True)
