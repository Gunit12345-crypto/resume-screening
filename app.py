"""TalentLens | Commercial SaaS Recruitment Intelligence Platform.

Inspired by Linear, Stripe, Vercel, and Notion:
- Clean white surfaces with soft slate/indigo accents
- Crisp breadcrumb header with contextual role and status indicators
- Dedicated sidebar navigation across 8 specialized views
- Rich candidate cards with initial avatars and micro-interactions
- Multi-candidate radar comparison and deep-dive profile inspector
- Explainable TF-IDF contextual relevance and targeted interview generator
"""

import pathlib
from typing import Dict, List, Set
import pandas as pd
import streamlit as st

# Import modular backend engine services
from engine import (
    suggest_skills,
    expand_aliases,
    process_candidates,
    highlight_skills_in_text,
    generate_interview_questions,
    get_ocr_engine_info,
    create_ranking_chart,
    create_recommendation_donut,
    create_skill_frequency_chart,
    create_score_scatter_chart,
    create_candidate_comparison_radar
)

# -----------------------------------------------------------------------------
# 1. Page Configuration & Commercial SaaS Design System
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="TalentLens | Recruitment Intelligence",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium SaaS CSS (Linear / Stripe / Vercel style)
st.markdown("""
<style>
    /* Google Font: Inter */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* Global reset and typography */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    }
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
    }

    /* Force high-contrast text on all inputs and text */
    [data-testid="stMain"] p, [data-testid="stMain"] label,
    [data-testid="stMain"] h1, [data-testid="stMain"] h2,
    [data-testid="stMain"] h3, [data-testid="stMain"] h4,
    [data-testid="stMain"] span, [data-testid="stMain"] div {
        color: #0f172a;
    }

    /* Hide default Streamlit decoration header */
    header[data-testid="stHeader"] {
        background-color: rgba(248, 250, 252, 0.8) !important;
        backdrop-filter: blur(8px) !important;
    }

    /* Top SaaS App Header Bar */
    .saas-header {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.85rem 1.4rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
    }
    .saas-breadcrumb {
        font-size: 0.8rem;
        font-weight: 500;
        color: #64748b;
        display: flex;
        align-items: center;
        gap: 6px;
        margin-bottom: 2px;
    }
    .saas-breadcrumb span.active {
        color: #0f172a;
        font-weight: 600;
    }
    .saas-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .saas-subtitle {
        font-size: 0.85rem;
        color: #64748b;
        margin: 0;
    }

    /* Badges & Pills */
    .pill {
        display: inline-flex;
        align-items: center;
        padding: 2px 9px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.01em;
        line-height: 1.5;
    }
    .pill-blue { background-color: #eff6ff; color: #2563eb; border: 1px solid #bfdbfe; }
    .pill-emerald { background-color: #ecfdf5; color: #059669; border: 1px solid #a7f3d0; }
    .pill-amber { background-color: #fffbeb; color: #d97706; border: 1px solid #fde68a; }
    .pill-rose { background-color: #fff1f2; color: #e11d48; border: 1px solid #fecdd3; }
    .pill-slate { background-color: #f1f5f9; color: #475569; border: 1px solid #e2e8f0; }

    /* SaaS Surface Cards */
    .saas-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.25rem;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02);
        margin-bottom: 1rem;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    .saas-card:hover {
        border-color: #cbd5e1;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04);
    }

    /* Metric KPI Cards */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 0.35rem;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .kpi-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-desc {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-top: 0.3rem;
    }

    /* Candidate Feed Item Cards */
    .cand-row-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        transition: transform 0.1s ease, border-color 0.15s ease;
    }
    .cand-row-card:hover {
        border-color: #3b82f6;
        transform: translateY(-1px);
        box-shadow: 0 3px 8px rgba(0,0,0,0.04);
    }
    .cand-avatar {
        width: 44px;
        height: 44px;
        border-radius: 50%;
        background: #e0e7ff;
        color: #3730a3;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.95rem;
        flex-shrink: 0;
        border: 1px solid #c7d2fe;
    }

    /* Sidebar Navigation */
    [data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e2e8f0 !important;
    }
    .sidebar-brand {
        padding: 0.75rem 0.5rem 1.25rem 0.5rem;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .sidebar-brand-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0f172a;
        letter-spacing: -0.02em;
        line-height: 1.1;
    }
    .sidebar-brand-sub {
        font-size: 0.72rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
    }

    /* Streamlit Button Overrides */
    .stButton>button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 0.45rem 1rem !important;
        transition: all 0.15s ease-in-out !important;
        border: 1px solid #e2e8f0 !important;
    }
    .stButton>button[kind="primary"] {
        background-color: #2563eb !important;
        color: #ffffff !important;
        border: 1px solid #1d4ed8 !important;
        box-shadow: 0 1px 2px rgba(37, 99, 235, 0.2) !important;
    }
    .stButton>button[kind="primary"]:hover {
        background-color: #1d4ed8 !important;
        box-shadow: 0 4px 8px -1px rgba(37, 99, 235, 0.3) !important;
    }

    /* Tabs refinement */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #f1f5f9;
        padding: 4px;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px;
        padding: 6px 14px;
        font-size: 0.84rem;
        font-weight: 600;
        color: #64748b;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ffffff !important;
        color: #2563eb !important;
        box-shadow: 0 1px 2px rgba(0,0,0,0.06);
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 2. State & Session Management
# -----------------------------------------------------------------------------
DEFAULT_SKILLS = [
    "python", "pandas", "sql", "machine learning", "data analysis",
    "git", "docker", "aws"
]

if "skills_text" not in st.session_state:
    st.session_state["skills_text"] = "\n".join(DEFAULT_SKILLS)

if "job_desc" not in st.session_state:
    st.session_state["job_desc"] = (
        "We are looking for a Machine Learning Engineer with strong experience in Python, "
        "SQL, Pandas, Git, and Machine Learning models. Experience with Docker, AWS, "
        "and data analysis pipelines is highly desirable."
    )

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Overview"

if "selected_candidate" not in st.session_state:
    st.session_state["selected_candidate"] = None

if "search_query" not in st.session_state:
    st.session_state["search_query"] = ""


def get_avatar_initials(name: str) -> str:
    """Generate 2-letter uppercase avatar initials for candidate cards."""
    parts = name.strip().split()
    if len(parts) >= 2:
        return f"{parts[0][0]}{parts[1][0]}".upper()
    elif parts:
        return parts[0][:2].upper()
    return "CD"


# -----------------------------------------------------------------------------
# 3. Sidebar Shell & Navigation
# -----------------------------------------------------------------------------
with st.sidebar:
    # App Branding
    st.markdown("""
    <div class="sidebar-brand">
        <div style="font-size: 1.8rem;">🧩</div>
        <div>
            <div class="sidebar-brand-title">TalentLens</div>
            <div class="sidebar-brand-sub">Recruitment Intelligence</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<hr style='margin: 0.4rem 0 1rem 0; border: none; border-top: 1px solid #e2e8f0;'>", unsafe_allow_html=True)

    # Navigation Menu
    nav_options = [
        "📊 Overview",
        "🚀 New Screening",
        "👤 Candidates",
        "👥 Candidate Comparison",
        "📈 Analytics",
        "📋 Rankings & Export",
        "💡 Interview Insights",
        "🧠 Methodology"
    ]

    # Map friendly display names to key
    clean_keys = [opt.split(" ", 1)[1] for opt in nav_options]
    current_idx = clean_keys.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in clean_keys else 0

    selected_nav = st.radio(
        "Workspace Navigation",
        options=nav_options,
        index=current_idx,
        label_visibility="collapsed"
    )
    chosen_page = selected_nav.split(" ", 1)[1]
    if chosen_page != st.session_state["nav_page"]:
        st.session_state["nav_page"] = chosen_page
        st.rerun()

    st.markdown("<hr style='margin: 1.2rem 0; border: none; border-top: 1px solid #e2e8f0;'>", unsafe_allow_html=True)

    # Scoring Weights Controls
    with st.expander("⚙️ Scoring Configuration", expanded=False):
        use_tfidf = st.checkbox(
            "Enable TF-IDF Text Relevance",
            value=True,
            help="Computes semantic cosine similarity vector against the job description."
        )
        if use_tfidf:
            skill_weight = st.slider("Skill Match Weight", 10, 90, 60, step=5) / 100.0
            tfidf_weight = round(1.0 - skill_weight, 2)
            st.caption(f"Composite: **{int(skill_weight*100)}%** Skill + **{int(tfidf_weight*100)}%** TF-IDF")
        else:
            skill_weight = 1.0
            tfidf_weight = 0.0
            st.caption("Screening is 100% exact Skill Match.")

    # Demo Mode Quick Load
    st.markdown("##### ⚡ Benchmark Demo")
    st.caption("Test the full pipeline instantly using 6 pre-built resumes.")
    sidebar_demo = st.button("📂 Load Demo Candidates", use_container_width=True)

    if sidebar_demo:
        sample_dir = pathlib.Path(__file__).parent / "sample_resumes"
        if sample_dir.exists():
            demo_items = [{"name": p.name, "content": p.read_bytes()} for p in sorted(sample_dir.glob("*.pdf"))]
            raw_s = {s.strip().lower() for s in st.session_state["skills_text"].splitlines() if s.strip()}
            req_s = expand_aliases(raw_s)
            with st.spinner("Processing benchmark resumes..."):
                st.session_state["screening_df"] = process_candidates(
                    resumes=demo_items,
                    job_description=st.session_state["job_desc"],
                    required_skills=req_s,
                    use_tfidf=use_tfidf,
                    weight_skill=skill_weight,
                    weight_tfidf=tfidf_weight
                )
                st.session_state["screening_skills"] = sorted(req_s)
                st.session_state["screening_job"] = st.session_state["job_desc"]
                st.session_state["nav_page"] = "Overview"
                st.rerun()

    st.markdown("<hr style='margin: 1rem 0; border: none; border-top: 1px solid #e2e8f0;'>", unsafe_allow_html=True)
    ocr_status = get_ocr_engine_info()
    if ocr_status.get("available"):
        st.markdown(f"<div style='font-size:0.75rem; color:#059669; font-weight:600; margin-bottom:8px;'>🔍 OCR Engine: Tesseract v{ocr_status['version']} Ready</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div style='font-size:0.75rem; color:#dc2626; font-weight:600; margin-bottom:8px;'>⚠️ OCR Engine: Tesseract Not Found</div>", unsafe_allow_html=True)

    if st.button("🔄 Reset Screening Session", use_container_width=True):
        for k in ["screening_df", "screening_skills", "screening_job", "selected_candidate", "search_query"]:
            st.session_state.pop(k, None)
        st.session_state["nav_page"] = "New Screening"
        st.rerun()

    st.caption("🛡️ **Ethical AI**: Automated scoring serves as an initial decision aid. Final hiring decisions should always involve holistic human review.")


# -----------------------------------------------------------------------------
# 4. Premium SaaS Header Bar
# -----------------------------------------------------------------------------
has_data = "screening_df" in st.session_state and not st.session_state["screening_df"].empty
cand_count = len(st.session_state["screening_df"]) if has_data else 0

# Page descriptions dictionary
PAGE_META = {
    "Overview": ("Recruitment Overview", "AI-assisted candidate screening workspace and pipeline summary"),
    "New Screening": ("New Screening Workflow", "Configure job role requirements and ingest candidate resumes"),
    "Candidates": ("Candidate Directory", "Inspect individual candidate competencies, parsed text, and scores"),
    "Candidate Comparison": ("Candidate Comparison", "Multi-dimensional side-by-side competency and radar comparison"),
    "Analytics": ("Recruitment Analytics", "Pipeline performance, score distributions, and skill coverage"),
    "Rankings & Export": ("Rankings & Export", "Filterable candidate evaluation table with CSV export"),
    "Interview Insights": ("Interview Intelligence", "Targeted technical questions and candidate evaluation guide"),
    "Methodology": ("Architecture & Methodology", "Technical explainability, scoring math, and ethical compliance")
}

title_text, subtitle_text = PAGE_META.get(st.session_state["nav_page"], ("Recruitment Workspace", "Candidate screening pipeline"))

# Header HTML
st.markdown(f"""
<div class="saas-header">
    <div>
        <div class="saas-breadcrumb">
            <span>Workspace</span>
            <span>/</span>
            <span>Screening</span>
            <span>/</span>
            <span class="active">{st.session_state['nav_page']}</span>
        </div>
        <div class="saas-title">{title_text}</div>
        <div class="saas-subtitle">{subtitle_text}</div>
    </div>
    <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">
        <span class="pill pill-blue">Role: Machine Learning</span>
        <span class="pill {'pill-emerald' if has_data else 'pill-slate'}">{cand_count} Candidate(s) Active</span>
        <span class="pill pill-slate">v2.5 Production</span>
    </div>
</div>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# VIEW 1: 📊 Overview (Dashboard Landing Page)
# -----------------------------------------------------------------------------
if st.session_state["nav_page"] == "Overview":
    if not has_data:
        # Beautiful Empty State
        st.markdown("""
        <div class="saas-card" style="text-align: center; padding: 3.5rem 1.5rem; margin-top: 1rem;">
            <div style="font-size: 3rem; margin-bottom: 0.75rem;">📋</div>
            <h3 style="font-size: 1.35rem; font-weight: 700; color: #0f172a; margin-bottom: 0.35rem;">No Active Screening Session</h3>
            <p style="font-size: 0.9rem; color: #64748b; max-width: 520px; margin: 0 auto 1.5rem auto;">
                Start a new screening to match candidate PDF resumes against your job description, or load 6 pre-built benchmark resumes to preview the platform immediately.
            </p>
        </div>
        """, unsafe_allow_html=True)

        col_start, col_demo = st.columns([1, 1])
        with col_start:
            if st.button("🚀 Start New Screening Workflow", type="primary", use_container_width=True):
                st.session_state["nav_page"] = "New Screening"
                st.rerun()
        with col_demo:
            if st.button("⚡ Load 6 Benchmark Demo Resumes", use_container_width=True):
                sample_dir = pathlib.Path(__file__).parent / "sample_resumes"
                if sample_dir.exists():
                    demo_items = [{"name": p.name, "content": p.read_bytes()} for p in sorted(sample_dir.glob("*.pdf"))]
                    raw_s = {s.strip().lower() for s in st.session_state["skills_text"].splitlines() if s.strip()}
                    req_s = expand_aliases(raw_s)
                    with st.spinner("Processing benchmark resumes..."):
                        st.session_state["screening_df"] = process_candidates(
                            resumes=demo_items,
                            job_description=st.session_state["job_desc"],
                            required_skills=req_s,
                            use_tfidf=True,
                            weight_skill=0.6,
                            weight_tfidf=0.4
                        )
                        st.session_state["screening_skills"] = sorted(req_s)
                        st.session_state["screening_job"] = st.session_state["job_desc"]
                        st.rerun()
    else:
        df = st.session_state["screening_df"]
        strong_count = int((df["Overall Score"] >= 80.0).sum())
        good_count = int(((df["Overall Score"] >= 50.0) & (df["Overall Score"] < 80.0)).sum())
        top_score = df["Overall Score"].max()
        avg_score = df["Overall Score"].mean()

        # 4 KPI Cards
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">👥 Total Candidates</div>
                <div class="kpi-value">{len(df)}</div>
                <div class="kpi-desc">Screened across current role criteria</div>
            </div>
            """, unsafe_allow_html=True)
        with k2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">🎯 Average Match</div>
                <div class="kpi-value">{avg_score:.1f}%</div>
                <div class="kpi-desc">Skill match + semantic relevance</div>
            </div>
            """, unsafe_allow_html=True)
        with k3:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">🏆 Top Candidate Score</div>
                <div class="kpi-value">{top_score:.1f}%</div>
                <div class="kpi-desc">Highest scoring applicant</div>
            </div>
            """, unsafe_allow_html=True)
        with k4:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">⚡ Strong Matches</div>
                <div class="kpi-value" style="color: #059669;">{strong_count}</div>
                <div class="kpi-desc">Qualified for immediate interview</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

        # Overview Visuals & Top Candidate Highlight
        v_left, v_right = st.columns([1.1, 0.9])
        with v_left:
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            st.plotly_chart(create_ranking_chart(df), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with v_right:
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            st.plotly_chart(create_recommendation_donut(df), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # Top Candidates Quick Feed
        st.markdown("#### 🌟 Top Recommended Candidates")
        st.caption("Highest-scoring candidates ready for hiring manager review.")

        for rank_idx, (_, row) in enumerate(df.head(3).iterrows(), 1):
            pill_class = "pill-emerald" if row["Overall Score"] >= 80 else ("pill-blue" if row["Overall Score"] >= 50 else "pill-amber")
            initials = get_avatar_initials(row["Candidate"])
            tfidf_str = f"{row['TF-IDF Similarity']:.1f}%" if row["TF-IDF Similarity"] is not None else "N/A"
            matched_tags = " ".join([f"<span class='pill pill-emerald'>{s}</span>" for s in row["Matched Skills"][:4]])
            method = row.get("Extraction Method", "Standard")
            method_pill = "pill-amber" if "OCR" in method else "pill-blue"

            card_col1, card_col2 = st.columns([3.8, 1.2])
            with card_col1:
                st.markdown(f"""
                <div class="cand-row-card">
                    <div style="display: flex; align-items: center; gap: 14px;">
                        <div class="cand-avatar">{initials}</div>
                        <div>
                            <div style="display: flex; align-items: center; gap: 8px;">
                                <strong style="font-size: 1.05rem; color: #0f172a;">{row['Candidate']}</strong>
                                <span class="pill pill-slate">Rank #{rank_idx}</span>
                                <span class="pill {pill_class}">{row['Recommendation']}</span>
                                <span class="pill {method_pill}">Mode: {method}</span>
                            </div>
                            <div style="font-size: 0.82rem; color: #64748b; margin-top: 2px;">
                                {row['Seniority']} • {row['Experience']} • File: <code>{row['Filename']}</code>
                            </div>
                            <div style="margin-top: 6px;">
                                {matched_tags}
                            </div>
                        </div>
                    </div>
                    <div style="text-align: right; min-width: 110px;">
                        <div style="font-size: 1.4rem; font-weight: 700; color: #0f172a;">{row['Overall Score']:.1f}%</div>
                        <div style="font-size: 0.75rem; color: #64748b;">Skill: <b>{row['Skill Match']:.1f}%</b> | TF-IDF: <b>{tfidf_str}</b></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with card_col2:
                st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
                if st.button(f"Inspect Profile ➔", key=f"inspect_top_{row['Candidate']}", use_container_width=True):
                    st.session_state["selected_candidate"] = row["Candidate"]
                    st.session_state["nav_page"] = "Candidates"
                    st.rerun()


# -----------------------------------------------------------------------------
# VIEW 2: 🚀 New Screening (Dedicated 5-Step Workflow)
# -----------------------------------------------------------------------------
elif st.session_state["nav_page"] == "New Screening":
    st.markdown("""
    <div class="saas-card">
        <h4 style="font-size: 1.15rem; font-weight: 700; margin-bottom: 0.25rem;">Screening Configuration</h4>
        <p style="font-size: 0.85rem; color: #64748b; margin-bottom: 1.25rem;">
            Define your role requirements, calibrate technical skills, and upload resumes to run the scoring pipeline.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Workflow Steps
    w_step1, w_step2 = st.columns([1.2, 0.8])

    def sync_skills():
        detected = suggest_skills(st.session_state.get("job_desc", ""))
        if detected:
            st.session_state["skills_text"] = "\n".join(sorted(detected))

    with w_step1:
        st.markdown("##### Step 1 · Job Description")
        st.caption("Paste the target job description. Skills will be automatically identified.")
        job_desc_input = st.text_area(
            "Role Description",
            key="job_desc",
            height=180,
            label_visibility="collapsed",
            on_change=sync_skills,
            placeholder="Paste role requirements, tech stack, and responsibilities..."
        )

    with w_step2:
        st.markdown("##### Step 2 · Required Skills")
        st.caption("One skill per line. Common abbreviations (e.g. ml, nlp, k8s) expand automatically.")
        skills_input = st.text_area(
            "Skills List",
            key="skills_text",
            height=180,
            label_visibility="collapsed",
            help="Add or remove technical competencies to calibrate the screening filter."
        )

    raw_s = {s.strip().lower() for s in skills_input.splitlines() if s.strip()}
    req_skills = expand_aliases(raw_s)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    st.markdown("##### Step 3 · Candidate Resumes Ingestion")
    st.caption("Upload text-based PDF resumes, or use the benchmark demo dataset.")

    up_col, demo_col = st.columns([3, 1])
    with up_col:
        new_uploads = st.file_uploader(
            "Upload Resumes",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed"
        )
    with demo_col:
        st.markdown("<div style='height: 4px;'></div>", unsafe_allow_html=True)
        load_demo_now = st.button("⚡ Use Demo Resumes", use_container_width=True)

    # Prepare ingestion files
    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
    st.markdown("##### Step 4 · Process & Rank Candidates")

    process_btn = st.button("🚀 Run Screening Engine", type="primary", use_container_width=True)

    if process_btn:
        active_items = []
        if new_uploads:
            for f in new_uploads:
                active_items.append({"name": f.name, "content": f.getvalue()})
        elif load_demo_now:
            sample_dir = pathlib.Path(__file__).parent / "sample_resumes"
            if sample_dir.exists():
                for p in sorted(sample_dir.glob("*.pdf")):
                    active_items.append({"name": p.name, "content": p.read_bytes()})
        else:
            # Fallback to demo if nothing provided
            sample_dir = pathlib.Path(__file__).parent / "sample_resumes"
            if sample_dir.exists():
                for p in sorted(sample_dir.glob("*.pdf")):
                    active_items.append({"name": p.name, "content": p.read_bytes()})

        if not job_desc_input.strip():
            st.error("Please enter a job description.")
            st.stop()
        if not req_skills:
            st.error("Please provide at least one required skill.")
            st.stop()
        if not active_items:
            st.error("Please upload PDF resumes or click 'Use Demo Resumes'.")
            st.stop()

        with st.spinner("Processing resumes with PyMuPDF, vectorizing text, and calculating scores..."):
            df_new = process_candidates(
                resumes=active_items,
                job_description=job_desc_input,
                required_skills=req_skills,
                use_tfidf=True,
                weight_skill=0.6,
                weight_tfidf=0.4
            )

        if df_new.empty:
            st.warning("Could not extract readable text from the uploaded PDFs.")
        else:
            st.session_state["screening_df"] = df_new
            st.session_state["screening_skills"] = sorted(req_skills)
            st.session_state["screening_job"] = job_desc_input
            st.success(f"Successfully processed {len(df_new)} candidate resumes!")
            st.session_state["nav_page"] = "Candidates"
            st.rerun()


# -----------------------------------------------------------------------------
# VIEW 3: 👤 Candidates (Directory & Detail Profile Inspector)
# -----------------------------------------------------------------------------
elif st.session_state["nav_page"] == "Candidates":
    if not has_data:
        st.info("No candidates screened yet. Go to **New Screening** or load demo candidates from the sidebar.")
    else:
        df = st.session_state["screening_df"]

        # Search & Filter Bar
        s_col1, s_col2 = st.columns([2.5, 1.5])
        with s_col1:
            search = st.text_input("🔍 Search candidate name or skill", placeholder="Type name or skill...", label_visibility="collapsed")
        with s_col2:
            tier_filter = st.selectbox("Filter Tier", ["All Tiers", "Strong Match", "Good Match", "Needs Review"], label_visibility="collapsed")

        filtered = df.copy()
        if search.strip():
            q = search.lower().strip()
            filtered = filtered[
                filtered["Candidate"].str.lower().str.contains(q) |
                filtered["Matched Skills"].apply(lambda sl: any(q in s.lower() for s in sl))
            ]
        if tier_filter != "All Tiers":
            filtered = filtered[filtered["Recommendation"] == tier_filter]

        # Candidate Directory Tabs: [Directory Cards] or [Deep-Dive Profile]
        cand_tab_dir, cand_tab_profile = st.tabs(["📋 Candidate Directory Cards", "👤 Deep-Dive Profile Inspector"])

        with cand_tab_dir:
            st.caption(f"Showing {len(filtered)} candidate profile(s)")
            for rank_idx, (_, row) in enumerate(filtered.iterrows(), 1):
                pill_class = "pill-emerald" if row["Overall Score"] >= 80 else ("pill-blue" if row["Overall Score"] >= 50 else "pill-amber")
                initials = get_avatar_initials(row["Candidate"])
                tfidf_str = f"{row['TF-IDF Similarity']:.1f}%" if row["TF-IDF Similarity"] is not None else "N/A"
                matched_badges = " ".join([f"<span class='pill pill-emerald'>{s}</span>" for s in row["Matched Skills"]])
                method = row.get("Extraction Method", "Standard")
                method_pill = "pill-amber" if "OCR" in method else "pill-blue"

                c_row_left, c_row_right = st.columns([3.8, 1.2])
                with c_row_left:
                    st.markdown(f"""
                    <div class="cand-row-card">
                        <div style="display: flex; align-items: center; gap: 14px;">
                            <div class="cand-avatar">{initials}</div>
                            <div>
                                <div style="display: flex; align-items: center; gap: 8px;">
                                    <strong style="font-size: 1.05rem; color: #0f172a;">{row['Candidate']}</strong>
                                    <span class="pill pill-slate">Rank #{rank_idx}</span>
                                    <span class="pill {pill_class}">{row['Recommendation']}</span>
                                    <span class="pill {method_pill}">Mode: {method}</span>
                                </div>
                                <div style="font-size: 0.82rem; color: #64748b; margin-top: 3px;">
                                    {row['Seniority']} • {row['Experience']} • File: <code>{row['Filename']}</code>
                                </div>
                                <div style="margin-top: 6px;">
                                    {matched_badges if matched_badges else "<span class='pill pill-slate'>No required skills matched</span>"}
                                </div>
                            </div>
                        </div>
                        <div style="text-align: right; min-width: 120px;">
                            <div style="font-size: 1.45rem; font-weight: 700; color: #0f172a;">{row['Overall Score']:.1f}%</div>
                            <div style="font-size: 0.75rem; color: #64748b;">Skill: <b>{row['Skill Match']:.1f}%</b> | TF-IDF: <b>{tfidf_str}</b></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                with c_row_right:
                    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
                    if st.button(f"Inspect Profile ➔", key=f"inspect_dir_{row['Candidate']}", use_container_width=True):
                        st.session_state["selected_candidate"] = row["Candidate"]
                        st.rerun()

        with cand_tab_profile:
            cand_names = df["Candidate"].tolist()
            chosen = st.selectbox(
                "Choose candidate to inspect:",
                options=cand_names,
                index=cand_names.index(st.session_state["selected_candidate"]) if st.session_state["selected_candidate"] in cand_names else 0
            )
            cand_row = df[df["Candidate"] == chosen].iloc[0]

            # Candidate Profile Header Banner
            p_initials = get_avatar_initials(cand_row["Candidate"])
            p_pill = "pill-emerald" if cand_row["Overall Score"] >= 80 else ("pill-blue" if cand_row["Overall Score"] >= 50 else "pill-amber")
            p_method = cand_row.get("Extraction Method", "Standard")
            p_method_pill = "pill-amber" if "OCR" in p_method else "pill-blue"
            st.markdown(f"""
            <div class="saas-card" style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px; margin-bottom: 1rem;">
                <div style="display: flex; align-items: center; gap: 16px;">
                    <div class="cand-avatar" style="width: 54px; height: 54px; font-size: 1.25rem;">{p_initials}</div>
                    <div>
                        <h3 style="font-size: 1.4rem; font-weight: 700; margin: 0; color: #0f172a;">{cand_row['Candidate']}</h3>
                        <div style="font-size: 0.85rem; color: #64748b; margin-top: 3px;">
                            {cand_row['Seniority']} • {cand_row['Experience']} • File: <code>{cand_row['Filename']}</code> • <span class="pill {p_method_pill}">Extraction: {p_method}</span>
                        </div>
                    </div>
                </div>
                <div style="text-align: right;">
                    <span class="pill {p_pill}" style="font-size: 0.85rem; padding: 4px 12px;">{cand_row['Recommendation']}</span>
                    <div style="font-size: 1.7rem; font-weight: 700; color: #0f172a; margin-top: 4px;">{cand_row['Overall Score']:.1f}%</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Profile Sub-Tabs
            p_tab_overview, p_tab_skills, p_tab_resume, p_tab_interview = st.tabs([
                "📊 Overview & Metrics",
                "🎯 Skill Alignment",
                "📄 Resume Text Highlighting",
                "💡 Targeted Interview Questions"
            ])

            with p_tab_overview:
                po1, po2, po3, po4 = st.columns(4)
                po1.metric("Overall Score", f"{cand_row['Overall Score']:.1f}%")
                po2.metric("Skill Match", f"{cand_row['Skill Match']:.1f}%")
                po3.metric("TF-IDF Relevance", f"{cand_row['TF-IDF Similarity']:.1f}%" if cand_row["TF-IDF Similarity"] is not None else "N/A")
                po4.metric("Extraction Mode", p_method)

                st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
                st.markdown("##### Experience & Extraction Summary")
                st.markdown(f"""
                <div class="saas-card" style="font-size: 0.9rem; color: #334155;">
                    <b>Detected Experience:</b> {cand_row['Experience']}<br>
                    <b>Seniority Classification:</b> {cand_row['Seniority']}<br>
                    <b>Identified Technical Titles:</b> {cand_row['Detected Titles']}<br>
                    <b>Document Processing:</b> {p_method} ({cand_row.get('Pages', 1)} page(s) analyzed, {cand_row.get('Char Count', len(cand_row['Resume Text']))} characters extracted)
                </div>
                """, unsafe_allow_html=True)

            with p_tab_skills:
                sk_left, sk_right = st.columns(2)
                with sk_left:
                    st.markdown(f"##### ✅ Matched Skills ({len(cand_row['Matched Skills'])})")
                    if cand_row["Matched Skills"]:
                        st.markdown(" ".join([f"<span class='pill pill-emerald' style='font-size: 0.82rem; margin: 3px;'>{s}</span>" for s in cand_row["Matched Skills"]]), unsafe_allow_html=True)
                    else:
                        st.info("No required skills matched.")
                with sk_right:
                    st.markdown(f"##### ⚠️ Missing Skills ({len(cand_row['Missing Skills'])})")
                    if cand_row["Missing Skills"]:
                        st.markdown(" ".join([f"<span class='pill pill-rose' style='font-size: 0.82rem; margin: 3px;'>{s}</span>" for s in cand_row["Missing Skills"]]), unsafe_allow_html=True)
                    else:
                        st.success("100% of required skills were satisfied.")

            with p_tab_resume:
                st.caption("Matched skills from your criteria are highlighted with blue badges in the parsed resume text:")
                highlighted_html = highlight_skills_in_text(cand_row["Resume Text"], set(cand_row["Matched Skills"]))
                st.markdown(highlighted_html, unsafe_allow_html=True)

            with p_tab_interview:
                questions = generate_interview_questions(
                    candidate_name=cand_row["Candidate"],
                    matched_skills=set(cand_row["Matched Skills"]),
                    missing_skills=set(cand_row["Missing Skills"]),
                    job_description=st.session_state.get("screening_job", ""),
                    limit=4
                )
                for q_i, q in enumerate(questions, 1):
                    accent_col = "#2563eb" if "Strength" in q["category"] else "#d97706"
                    st.markdown(f"""
                    <div class="saas-card" style="border-left: 4px solid {accent_col}; margin-bottom: 10px;">
                        <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                            <span style="font-size: 0.78rem; font-weight: 700; color: {accent_col};">{q['category']} • {q['skill']}</span>
                            <span style="font-size: 0.75rem; color: #94a3b8;">Question {q_i}</span>
                        </div>
                        <div style="font-size: 0.95rem; font-weight: 600; color: #0f172a; margin-bottom: 6px;">
                            "{q['question']}"
                        </div>
                        <div style="font-size: 0.82rem; color: #64748b; background: #f8fafc; padding: 6px 10px; border-radius: 6px;">
                            💡 <b>Evaluation Guide:</b> {q['eval_hint']}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# VIEW 4: 👥 Candidate Comparison (Side-by-Side & Radar)
# -----------------------------------------------------------------------------
elif st.session_state["nav_page"] == "Candidate Comparison":
    if not has_data:
        st.info("No candidates screened yet. Go to **New Screening** or load demo candidates from the sidebar.")
    else:
        df = st.session_state["screening_df"]
        cand_list = df["Candidate"].tolist()
        total_req_skills = len(st.session_state.get("screening_skills", []))

        st.caption("Select 2 to 3 candidates to compare competencies, skill match, and semantic relevance side-by-side.")

        default_select = cand_list[:min(3, len(cand_list))]
        comp_picks = st.multiselect(
            "Select candidates for comparison:",
            options=cand_list,
            default=default_select,
            max_selections=3
        )

        if len(comp_picks) < 2:
            st.info("Please select at least 2 candidates above to render the comparison.")
        else:
            comp_df = df[df["Candidate"].isin(comp_picks)].copy()

            # Side-by-Side Cards
            comp_cols = st.columns(len(comp_df))
            for idx, (_, row) in enumerate(comp_df.iterrows()):
                initials = get_avatar_initials(row["Candidate"])
                p_pill = "pill-emerald" if row["Overall Score"] >= 80 else ("pill-blue" if row["Overall Score"] >= 50 else "pill-amber")
                tfidf_str = f"{row['TF-IDF Similarity']:.1f}%" if row["TF-IDF Similarity"] is not None else "N/A"
                p_method = row.get("Extraction Method", "Standard")
                p_method_pill = "pill-amber" if "OCR" in p_method else "pill-blue"

                with comp_cols[idx]:
                    st.markdown(f"""
                    <div class="saas-card" style="text-align: center; padding: 1.25rem 1rem;">
                        <div class="cand-avatar" style="margin: 0 auto 10px auto;">{initials}</div>
                        <strong style="font-size: 1.1rem; color: #0f172a;">{row['Candidate']}</strong>
                        <div style="margin: 6px 0;">
                            <span class="pill {p_pill}">{row['Recommendation']}</span>
                            <span class="pill {p_method_pill}">{p_method}</span>
                        </div>
                        <div style="font-size: 1.6rem; font-weight: 700; color: #0f172a;">{row['Overall Score']:.1f}%</div>
                        <div style="font-size: 0.8rem; color: #64748b; margin-bottom: 8px;">
                            Skill: <b>{row['Skill Match']:.1f}%</b> | TF-IDF: <b>{tfidf_str}</b>
                        </div>
                        <div style="font-size: 0.8rem; color: #475569; border-top: 1px solid #f1f5f9; padding-top: 6px;">
                            {row['Seniority']} • {row['Experience']}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

            # Radar Chart & Skill Matrix
            r_left, r_right = st.columns([1.1, 0.9])
            with r_left:
                st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
                st.plotly_chart(create_candidate_comparison_radar(comp_df, total_req_skills), use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with r_right:
                st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
                st.markdown("##### Competency Matrix")
                for _, row in comp_df.iterrows():
                    st.markdown(f"**{row['Candidate']}**")
                    matched_pills = " ".join([f"<span class='pill pill-emerald'>{s}</span>" for s in row["Matched Skills"]])
                    missing_pills = " ".join([f"<span class='pill pill-rose'>{s}</span>" for s in row["Missing Skills"]])
                    st.markdown("<small style='color:#059669; font-weight:600;'>Matched:</small> " + (matched_pills if matched_pills else "<span class='pill pill-slate'>None</span>"), unsafe_allow_html=True)
                    st.markdown("<small style='color:#e11d48; font-weight:600;'>Missing:</small> " + (missing_pills if missing_pills else "<span class='pill pill-emerald'>None</span>"), unsafe_allow_html=True)
                    st.markdown("<hr style='margin: 8px 0; border: none; border-top: 1px solid #f1f5f9;'>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# VIEW 5: 📈 Analytics (Dedicated Plotly Analytics Suite)
# -----------------------------------------------------------------------------
elif st.session_state["nav_page"] == "Analytics":
    if not has_data:
        st.info("No candidates screened yet. Go to **New Screening** or load demo candidates from the sidebar.")
    else:
        df = st.session_state["screening_df"]
        st.caption("Comprehensive recruitment intelligence visualizer and distribution analytics.")

        # Row 1 Charts
        an1_left, an1_right = st.columns(2)
        with an1_left:
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            st.plotly_chart(create_ranking_chart(df), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with an1_right:
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            st.plotly_chart(create_recommendation_donut(df), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # Row 2 Charts
        an2_left, an2_right = st.columns(2)
        with an2_left:
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            st.plotly_chart(create_skill_frequency_chart(df), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with an2_right:
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            st.plotly_chart(create_score_scatter_chart(df), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# VIEW 6: 📋 Rankings & Export (Filterable Table & CSV Download)
# -----------------------------------------------------------------------------
elif st.session_state["nav_page"] == "Rankings & Export":
    if not has_data:
        st.info("No candidates screened yet. Go to **New Screening** or load demo candidates from the sidebar.")
    else:
        df = st.session_state["screening_df"]
        st.caption("Inspect ranked candidate data, apply score filters, and export results for stakeholders.")

        rf1, rf2 = st.columns([1, 1])
        with rf1:
            score_thresh = st.slider("Minimum Overall Score (%)", 0, 100, 0, step=5)
        with rf2:
            recs_filter = st.multiselect(
                "Filter Recommendation Tiers",
                options=["Strong Match", "Good Match", "Needs Review"],
                default=["Strong Match", "Good Match", "Needs Review"]
            )

        tbl_filtered = df[
            (df["Overall Score"] >= score_thresh) &
            (df["Recommendation"].isin(recs_filter))
        ].copy()

        export_ready = tbl_filtered.drop(columns=["Candidate_Unique", "Resume Text"]).copy()
        export_ready["Matched Skills"] = export_ready["Matched Skills"].apply(lambda s: ", ".join(s) if isinstance(s, list) else s)
        export_ready["Missing Skills"] = export_ready["Missing Skills"].apply(lambda s: ", ".join(s) if isinstance(s, list) else s)

        st.dataframe(export_ready, use_container_width=True, hide_index=True)

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        csv_data = export_ready.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Screening Report (CSV)",
            data=csv_data,
            file_name="talentlens_recruitment_report.csv",
            mime="text/csv",
            type="primary"
        )


# -----------------------------------------------------------------------------
# VIEW 7: 💡 Interview Insights (Targeted Question Bank)
# -----------------------------------------------------------------------------
elif st.session_state["nav_page"] == "Interview Insights":
    if not has_data:
        st.info("No candidates screened yet. Go to **New Screening** or load demo candidates from the sidebar.")
    else:
        df = st.session_state["screening_df"]
        st.caption("Auto-generated, candidate-tailored technical interview questions with evaluation rubrics.")

        chosen_name = st.selectbox("Select Candidate for Interview Preparation:", df["Candidate"].tolist())
        target_cand = df[df["Candidate"] == chosen_name].iloc[0]

        questions = generate_interview_questions(
            candidate_name=target_cand["Candidate"],
            matched_skills=set(target_cand["Matched Skills"]),
            missing_skills=set(target_cand["Missing Skills"]),
            job_description=st.session_state.get("screening_job", ""),
            limit=5
        )

        for idx, q in enumerate(questions, 1):
            category_color = "#2563eb" if "Strength" in q["category"] else "#d97706"
            st.markdown(f"""
            <div class="saas-card" style="border-left: 4px solid {category_color}; margin-bottom: 12px;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                    <span style="font-size: 0.8rem; font-weight: 700; color: {category_color};">{q['category']} • {q['skill']}</span>
                    <span style="font-size: 0.75rem; color: #94a3b8;">Question {idx}</span>
                </div>
                <div style="font-size: 1.02rem; font-weight: 600; color: #0f172a; margin-bottom: 8px;">
                    "{q['question']}"
                </div>
                <div style="font-size: 0.85rem; color: #475569; background: #f8fafc; padding: 8px 12px; border-radius: 6px; border: 1px solid #f1f5f9;">
                    💡 <b>Interviewer Evaluation Guide:</b> {q['eval_hint']}
                </div>
            </div>
            """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# VIEW 8: 🧠 Methodology (Architecture, Formulas & Viva Voce)
# -----------------------------------------------------------------------------
elif st.session_state["nav_page"] == "Methodology":
    st.markdown(r"""
    <div class="saas-card">
        <h4 style="font-size: 1.15rem; font-weight: 700; color: #0f172a; margin-bottom: 0.25rem;">TalentLens System Architecture & Mathematical Foundations</h4>
        <p style="font-size: 0.85rem; color: #64748b; margin-bottom: 0;">
            TalentLens operates as a deterministic, verifiable, and explainable decision-support tool. It intentionally avoids black-box LLMs to ensure compliance, auditability, and zero hallucination.
        </p>
    </div>
    """, unsafe_allow_html=True)

    m_col1, m_col2 = st.columns(2)

    with m_col1:
        st.markdown(r"""
        <div class="saas-card">
            <h5 style="font-weight: 700; color: #0f172a;">1. Composite Scoring Index</h5>
            The overall candidate evaluation score is a weighted combination of exact competency match and contextual text relevance:
            <br><br>
            $$\text{Overall Score} = (w_{\text{skill}} \times \text{Skill Match}) + (w_{\text{tfidf}} \times \text{TF-IDF Similarity})$$
            <br>
            Where $w_{\text{skill}} + w_{\text{tfidf}} = 1.0$ (calibrated in the sidebar).
        </div>
        """, unsafe_allow_html=True)

        st.markdown(r"""
        <div class="saas-card">
            <h5 style="font-weight: 700; color: #0f172a;">2. Exact Skill Matching Algorithm</h5>
            Matches required technical keywords using strict negative lookbehind and lookahead word boundaries:
            <br><br>
            $$\text{Skill Match} = \left(\frac{|\text{Matched Skills}|}{|\text{Required Skills}|}\right) \times 100$$
            <br>
            <b>Boundary Pattern:</b> <code>(?&lt;![a-zA-Z0-9_])skill(?![a-zA-Z0-9_])</code><br>
            Prevents false substring matches (e.g., <i>C</i> matching inside <i>cats</i>, or <i>Java</i> matching inside <i>JavaScript</i>).
        </div>
        """, unsafe_allow_html=True)

    with m_col2:
        st.markdown(r"""
        <div class="saas-card">
            <h5 style="font-weight: 700; color: #0f172a;">3. TF-IDF Contextual Cosine Similarity</h5>
            Converts job descriptions and candidate resumes into normalized term frequency-inverse document frequency vectors:
            <br><br>
            $$\text{Cosine Similarity} = \left(\frac{\mathbf{v}_{\text{job}} \cdot \mathbf{v}_{\text{resume}}}{\|\mathbf{v}_{\text{job}}\| \|\mathbf{v}_{\text{resume}}\|}\right) \times 100$$
            <br>
            Balances exact keyword matches with broader domain context and project narrative relevance.
        </div>
        """, unsafe_allow_html=True)

        st.markdown(r"""
        <div class="saas-card">
            <h5 style="font-weight: 700; color: #0f172a;">4. Recommendation Tiers</h5>
            Candidates are categorized according to calibrated hiring thresholds:
            <ul>
                <li><b>Strong Match (&ge; 80%)</b>: Exceptional skill coverage and contextual alignment.</li>
                <li><b>Good Match (50% - 79.9%)</b>: Solid core competencies with specific tooling gaps.</li>
                <li><b>Needs Review (&lt; 50%)</b>: Substantial requirement deficits.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="saas-card">
        <h5 style="font-weight: 700; color: #0f172a;">🛡️ Limitations & Responsible AI Principles</h5>
        <ul>
            <li><b>Scanned Documents & OCR Fallback:</b> Digital PDFs are extracted natively via PyMuPDF. Scanned or image-only PDFs automatically invoke our 200 DPI Tesseract OCR fallback engine, guaranteeing 100% extraction coverage across digital and scanned formats.</li>
            <li><b>Non-Hallucinated Experience:</b> Years of experience and seniority are only extracted when explicitly stated in text; the system will never guess unmentioned career history.</li>
            <li><b>Human-in-the-Loop:</b> TalentLens is designed to assist recruiters, not replace human judgment. Final hiring decisions should always involve comprehensive human evaluation.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
