import re
from typing import Set

import pymupdf as fitz
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ------------------------- Page setup and styling -------------------------
st.set_page_config(page_title="TalentLens | Resume Screening", page_icon="🧩", layout="wide")

st.markdown("""
<style>
    .stApp {background: #f5f7fb;}
    /* Force readable dark text throughout the light main canvas */
    [data-testid="stMain"] *, [data-testid="stMain"] p,
    [data-testid="stMain"] label, [data-testid="stMain"] h1,
    [data-testid="stMain"] h2, [data-testid="stMain"] h3,
    [data-testid="stMain"] h4, [data-testid="stMain"] span {
        color: #172033;
    }
    [data-testid="stMain"] textarea, [data-testid="stMain"] input {
        color: #172033 !important;
        background-color: #ffffff !important;
    }
    [data-testid="stMain"] textarea::placeholder,
    [data-testid="stMain"] input::placeholder {
        color: #64748b !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] {background: #101c35;}
    [data-testid="stSidebar"] * {color: #f4f7ff;}
    .hero {
        padding: 1.3rem 1.5rem; border-radius: 18px; color: white;
        background: linear-gradient(120deg,#12213d,#2463a6);
        margin-bottom: 1rem;
    }
    .hero h1 {margin: 0; color: white !important;}
    .hero p {margin: .45rem 0 0 0; color: #d9e8ff !important;}
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e4e9f2; padding: 14px;
        border-radius: 14px;
    }
    div[data-testid="stMetric"] * {color: #172033 !important;}
    .candidate {
        background: white; border: 1px solid #e4e9f2; border-radius: 14px;
        padding: 1rem; margin: .4rem 0;
    }
    .small-muted {color:#64748b; font-size:.9rem;}
    .stButton>button {border-radius: 10px; font-weight: 600;}
</style>
""", unsafe_allow_html=True)

# ------------------------- Helpers -------------------------
SKILL_DICT = {
    "python", "pandas", "sql", "streamlit", "machine learning", "data analysis",
    "excel", "tableau", "deep learning", "nlp", "natural language processing",
    "c++", "java", "aws", "docker", "git", "pytorch", "tensorflow", "numpy",
    "scikit-learn", "data visualization", "javascript", "html", "css", "mongodb",
    "linux", "statistics", "communication", "project management"
}
ALIASES = {"ml": "machine learning", "nlp": "natural language processing",
           "sklearn": "scikit-learn", "js": "javascript"}

def expand_aliases(skills: Set[str]) -> Set[str]:
    cleaned = {s.strip().lower() for s in skills if s.strip()}
    expanded = set(cleaned)
    for skill in cleaned:
        if skill in ALIASES:
            expanded.add(ALIASES[skill])
    return expanded

def suggest_skills(description: str) -> Set[str]:
    text = description.lower()
    found = set()
    for skill in SKILL_DICT:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"
        if re.search(pattern, text):
            found.add(skill)
    for alias, canonical in ALIASES.items():
        if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", text):
            found.add(canonical)
    return found

def extract_pdf_text(pdf_bytes: bytes) -> str:
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            return "\n".join(page.get_text() for page in doc).strip()
    except Exception:
        return ""

def candidate_name(text: str) -> str:
    for line in text.splitlines()[:15]:
        stripped = line.strip()
        match = re.match(r"^(?:name\s*[:\-]\s*)([^\n]+)", stripped, re.IGNORECASE)
        if match:
            return match.group(1).strip()[:100]
    skip_headers = {"resume", "curriculum vitae", "cv", "profile", "bio", "contact"}
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and stripped.lower() not in skip_headers:
            return stripped[:100]
    return "Unknown candidate"

def match_skills(text: str, required: Set[str]) -> Set[str]:
    lowered = text.lower()
    found = set()
    for skill in required:
        pattern = r"(?<!\w)" + re.escape(skill.lower()) + r"(?!\w)"
        if re.search(pattern, lowered):
            found.add(skill)
    return found

def recommendation(score: float) -> str:
    return "Strong Match" if score >= 80 else ("Good Match" if score >= 50 else "Needs Review")

# ------------------------- Sidebar -------------------------
with st.sidebar:
    st.markdown("## 🧩 TalentLens")
    st.caption("Resume Screening Assistant")
    st.divider()
    st.markdown("### Screening settings")
    use_tfidf = st.checkbox("Enable TF-IDF similarity", value=True,
                            help="Adds a text similarity score based on word importance.")
    st.markdown("---")
    st.caption("Built for demonstration and decision support.")
    st.caption("Review resumes manually before making hiring decisions.")

# ------------------------- Main header -------------------------
st.markdown("""
<div class="hero">
    <h1>🧩 TalentLens</h1>
    <p>Resume screening and candidate comparison dashboard</p>
</div>
""", unsafe_allow_html=True)

st.markdown("### 1 · Define the role")

if "skills_text" not in st.session_state:
    st.session_state["skills_text"] = "\n".join([
        "python", "pandas", "sql", "machine learning", "data analysis"
    ])

def sync_suggested_skills():
    detected = suggest_skills(st.session_state.get("job_desc", ""))
    if detected:
        st.session_state["skills_text"] = "\n".join(sorted(detected))

job_desc = st.text_area(
    "Job description",
    placeholder="Paste the job description here. Include responsibilities and required skills...",
    height=140,
    key="job_desc",
    on_change=sync_suggested_skills,
)

skills_text = st.text_area(
    "Required skills — one skill per line",
    key="skills_text",
    height=120,
    help="Suggested skills are detected from a small built-in vocabulary. Edit this list before screening."
)
required_skills = expand_aliases({s.strip() for s in skills_text.splitlines() if s.strip()})

suggested = suggest_skills(job_desc) if job_desc.strip() else set()
if suggested:
    st.info("Suggested from the job description: " + ", ".join(sorted(suggested)))

st.markdown("### 2 · Upload resumes")
uploads = st.file_uploader("Upload multiple text-based PDF resumes", type=["pdf"], accept_multiple_files=True)

screen = st.button("🚀 Screen candidates", type="primary", use_container_width=True)

if screen:
    if not job_desc.strip():
        st.error("Please add a job description.")
        st.stop()
    if not uploads:
        st.error("Please upload at least one PDF.")
        st.stop()
    if not required_skills:
        st.error("Please enter at least one required skill.")
        st.stop()

    vectorizer = None
    job_vector = None
    tfidf_ready = False
    if use_tfidf:
        try:
            vectorizer = TfidfVectorizer(stop_words="english")
            job_vector = vectorizer.fit_transform([job_desc.strip()])
            tfidf_ready = True
        except ValueError:
            st.warning("TF-IDF could not be calculated for this job description. Skill matching will still be used.")

    records = []
    seen = set()
    progress = st.progress(0, text="Reading resumes...")
    for idx, uploaded in enumerate(uploads):
        if uploaded.name in seen:
            st.warning(f"Duplicate file skipped: {uploaded.name}")
            continue
        seen.add(uploaded.name)
        text = extract_pdf_text(uploaded.getvalue())
        if not text:
            st.warning(f"Could not extract text from {uploaded.name}. It may be scanned or damaged.")
            progress.progress((idx + 1) / len(uploads))
            continue

        name = candidate_name(text)
        found = match_skills(text, required_skills)
        missing = required_skills - found
        skill_score = 100 * len(found) / len(required_skills) if required_skills else 0
        tfidf_score = None

        if use_tfidf and tfidf_ready:
            try:
                resume_vec = vectorizer.transform([text])
                tfidf_score = float(cosine_similarity(job_vector, resume_vec)[0][0] * 100)
            except Exception:
                tfidf_score = None

        overall = (skill_score + tfidf_score) / 2 if tfidf_score is not None else skill_score
        records.append({
            "Candidate": name,
            "Filename": uploaded.name,
            "Overall Score": round(overall, 1),
            "Skill Match": round(skill_score, 1),
            "TF-IDF Similarity": round(tfidf_score, 1) if tfidf_score is not None else None,
            "Matched Skills": sorted(found),
            "Missing Skills": sorted(missing),
            "Recommendation": recommendation(overall),
            "Resume Text": text
        })
        progress.progress((idx + 1) / len(uploads))
    progress.empty()

    if not records:
        st.warning("No readable resumes were processed.")
        st.stop()

    df = pd.DataFrame(records).sort_values("Overall Score", ascending=False).reset_index(drop=True)
    st.session_state["screening_df"] = df
    st.session_state["screening_skills"] = sorted(required_skills)
    st.session_state["screening_job"] = job_desc

# ------------------------- Display stored results -------------------------
if "screening_df" in st.session_state:
    df = st.session_state["screening_df"]
    skills = st.session_state.get("screening_skills", [])
    st.divider()
    st.markdown("## 3 · Screening dashboard")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candidates", len(df))
    c2.metric("Average score", f"{df['Overall Score'].mean():.1f}%")
    c3.metric("Top score", f"{df['Overall Score'].max():.1f}%")
    c4.metric("Strong matches", int((df["Overall Score"] >= 80).sum()))

    tabs = st.tabs(["📊 Overview", "👤 Candidate profiles", "📋 Ranked table", "🧠 How scoring works"])

    with tabs[0]:
        left, right = st.columns(2)
        with left:
            st.markdown("#### Candidate score comparison")
            chart_df = df[["Candidate", "Overall Score"]].set_index("Candidate")
            st.bar_chart(chart_df)
        with right:
            st.markdown("#### Recommendation distribution")
            counts = df["Recommendation"].value_counts()
            st.bar_chart(counts)

        st.markdown("#### Skills most frequently found")
        frequency = {}
        for row in df.to_dict("records"):
            for skill in row["Matched Skills"]:
                frequency[skill] = frequency.get(skill, 0) + 1
        if frequency:
            st.bar_chart(pd.Series(frequency).sort_values(ascending=False))
        else:
            st.caption("No required skills were found in the uploaded resumes.")

    with tabs[1]:
        choices = df["Candidate"].tolist()
        selected = st.selectbox("Choose a candidate to inspect", choices)
        row = df[df["Candidate"] == selected].iloc[0]
        st.markdown(f"### {row['Candidate']}")
        st.caption(row["Filename"])
        a, b, c = st.columns(3)
        a.metric("Overall score", f"{row['Overall Score']:.1f}%")
        b.metric("Skill match", f"{row['Skill Match']:.1f}%")
        c.metric("Recommendation", row["Recommendation"])
        st.markdown("#### Matched skills")
        if row["Matched Skills"]:
            st.success(" · ".join(row["Matched Skills"]))
        else:
            st.info("No matched skills detected.")
        st.markdown("#### Missing skills")
        if row["Missing Skills"]:
            st.warning(" · ".join(row["Missing Skills"]))
        else:
            st.success("No missing skills from the current requirement list.")
        if row["TF-IDF Similarity"] is not None:
            st.metric("TF-IDF similarity", f"{row['TF-IDF Similarity']:.1f}%")
        with st.expander("Extracted resume text"):
            st.text(row["Resume Text"])

    with tabs[2]:
        min_score = st.slider("Minimum overall score", 0, 100, 0)
        filtered = df[df["Overall Score"] >= min_score].copy()
        show_df = filtered.drop(columns=["Resume Text"]).copy()
        show_df["Matched Skills"] = show_df["Matched Skills"].apply(lambda s: ", ".join(s) if isinstance(s, list) else s)
        show_df["Missing Skills"] = show_df["Missing Skills"].apply(lambda s: ", ".join(s) if isinstance(s, list) else s)
        st.dataframe(show_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download screening results (CSV)",
            data=show_df.to_csv(index=False).encode("utf-8"),
            file_name="talentlens_screening_results.csv",
            mime="text/csv"
        )

    with tabs[3]:
        st.markdown(r"""
**Skill match score**

The system searches each resume for the skills in the editable requirement list.

\[
\text{Skill Match} = \frac{\text{Matched Skills}}{\text{Required Skills}} \times 100
\]

**TF-IDF similarity (optional)**

TF-IDF represents text using weighted word values. Cosine similarity compares the job-description vector with the resume vector.

**Overall score**

When TF-IDF is available, the system takes a simple average of the skill-match score and TF-IDF similarity. Otherwise, it uses the skill-match score.

**Recommendation thresholds**

- 80% and above: Strong Match
- 50% to below 80%: Good Match
- Below 50%: Needs Review

These labels are screening aids, not automatic hiring decisions.
""")

    st.caption("⚠️ Scores reflect text-based matching and may miss context. Use human review and avoid treating the score as a final hiring decision.")
else:
    st.info("Enter a job description, add or edit required skills, upload PDF resumes, and click **Screen candidates**.")
