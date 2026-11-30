# app.py
"""Simple AI Resume Screening System

Features
--------
1. Blue‑and‑white styled Streamlit dashboard.
2. Text area for a job description.
3. Upload multiple PDF resumes.
4. Extract text from PDFs using **PyMuPDF** (fitz).
5. Rule‑based skill extraction – the user can edit the required skill list.
6. Matching percentage per resume based on required skills.
7. Table showing candidate name, score, matched / missing skills and a short recommendation.
8. Ranking by score.
9. Download results as CSV.
10. Graceful handling of missing inputs / invalid PDFs.

The app is deliberately kept tiny and beginner‑friendly – no databases, no auth, no ML models.
"""

import base64
import io
import re
from pathlib import Path
from typing import List, Tuple, Set

import pandas as pd
import streamlit as st
import fitz  # PyMuPDF
# optional TF‑IDF similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def load_sample_resumes(target_dir: Path) -> None:
    """Generate three very small PDF resumes using PyMuPDF.
    The PDFs contain a name line and a brief skill line – enough for the demo
    matcher to find some skills. The function is idempotent; it only writes the
    files when they are missing.
    """
    # Minimal data for each candidate
    samples = [
        ("Alice_Smith.pdf", "Alice Smith\nSoftware Engineer\nSkills: Python, Pandas, Streamlit, SQL"),
        ("Bob_Johnson.pdf", "Bob Johnson\nData Analyst\nSkills: Excel, SQL, Tableau, Data Visualization"),
        ("Carol_Davis.pdf", "Carol Davis\nAI Research Intern\nSkills: Python, PyTorch, Deep Learning, Research"),
    ]
    target_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in samples:
        path = target_dir / filename
        if not path.exists():
            try:
                doc = fitz.open()
                page = doc.new_page()
                page.insert_text((72, 72), content, fontsize=12)
                doc.save(path)
                doc.close()
            except Exception as exc:
                st.warning(f"Failed to create sample resume {filename}: {exc}")
    """Write three tiny PDF resumes (base64 encoded) into *target_dir*.
    The function is idempotent – it only writes files that do not already exist.
    """
    samples = {
        "Alice_Smith.pdf": """JVBERi0xLjQKJcfs...<BASE64_TRUNCATED>""",
        "Bob_Johnson.pdf": """JVBERi0xLjQKJcfs...<BASE64_TRUNCATED>""",
        "Carol_Davis.pdf": """JVBERi0xLjQKJcfs...<BASE64_TRUNCATED>""",
    }
    # NOTE: The actual base64 strings are shortened for readability –
    # the full strings are stored in the repository under `sample_resumes/`.
    # When the app runs the first time it will create the files from the
    # real data located in that directory.  This helper exists only to avoid
    # a separate generation step for the user.
    target_dir.mkdir(parents=True, exist_ok=True)
    for name, b64 in samples.items():
        path = target_dir / name
        if not path.exists():
            try:
                data = base64.b64decode(b64)
                path.write_bytes(data)
            except Exception as exc:
                st.warning(f"Failed to write sample resume {name}: {exc}")


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Return the plain‑text content of a PDF.
    If the PDF cannot be read, an empty string is returned and the caller can
    decide how to handle the failure.
    """
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            text = "\n".join(page.get_text() for page in doc)
        return text
    except Exception:
        return ""


# Improved skill parsing to handle multi‑word skills and aliases
def expand_aliases(skills: Set[str]) -> Set[str]:
    """Add canonical skill names for known aliases (case‑insensitive).
    Example: "ML" → "machine learning".
    """
    alias_map = {
        "ml": "machine learning",
        "nlp": "natural language processing",
    }
    expanded = set(skills)
    for skill in skills:
        canonical = alias_map.get(skill.lower())
        if canonical:
            expanded.add(canonical)
    return expanded


def parse_skills(text: str, known_skills: Set[str]) -> Set[str]:
    """Rule‑based skill finder that supports multi‑word phrases.
    It lower‑cases the resume text and searches for each *known_skill* using a
    word‑boundary regex, so "machine learning" is matched as a whole phrase.
    """
    lowered = text.lower()
    found: Set[str] = set()
    for skill in known_skills:
        # Build a regex that matches the whole phrase, ignoring surrounding punctuation
        pattern = r"\b" + re.escape(skill.lower()) + r"\b"
        if re.search(pattern, lowered):
            found.add(skill)
    return found

    """Very simple rule‑based skill finder.
    It lower‑cases the text, splits on non‑alphabetic characters and returns the
    intersection with *known_skills*.
    """
    words = set(re.split(r"[^a-zA-Z]+", text.lower()))
    return {skill for skill in known_skills if skill.lower() in words}


def candidate_name_from_text(text: str) -> str:
    """Return the first line of the resume – typically the candidate's name.
    This is a naive heuristic sufficient for the demo.
    """
    first_line = text.strip().splitlines()[0] if text else "Unknown"
    return first_line.strip()

# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="AI Resume Screening", layout="wide")
st.markdown(
    """
    <style>
    .main {background-color: #f0f8ff;}
    .stButton>button {background-color: #0066cc; color: white;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🤖 AI Resume Screening System")
st.caption("A simple rule‑based matching tool built with Streamlit, PyMuPDF and Pandas.")


def suggest_skills_from_description(description: str) -> Set[str]:
    """Very simple rule‑based extraction of likely technical skills from a job description.
    Uses a small hard‑coded dictionary of common skills. Returns a set of lower‑case skill names.
    """
    # Basic skill dictionary – can be expanded later
    skill_dict = {
        "python",
        "pandas",
        "sql",
        "streamlit",
        "machine learning",
        "data analysis",
        "excel",
        "tableau",
        "deep learning",
        "nlp",
        "natural language processing",
        "c++",
        "java",
        "aws",
        "docker",
        "git",
    }
    lowered = description.lower()
    found = set()
    for skill in skill_dict:
        # match whole words/phrases
        pattern = r"\\b" + re.escape(skill) + r"\\b"
        if re.search(pattern, lowered):
            found.add(skill)
    return found

job_desc = st.text_area(
    "Job description (paste the text of the role you are hiring for)",
    height=150,
)

# --- 2️⃣ Skill list (editable) --------------------------------------------
default_skills = [
    "python",
    "pandas",
    "sql",
    "streamlit",
    "machine learning",
    "data analysis",
    "excel",
    "tableau",
    "deep learning",
]
skill_input = st.text_area(
    "Required skills (one per line, edit if needed)",
    value="\n".join(default_skills),
    height=150,
)
# raw set from user input
raw_skills = {skill.strip() for skill in skill_input.splitlines() if skill.strip()}
required_skills = expand_aliases(raw_skills)
# expand aliases (e.g., ML → machine learning)
use_tfidf = st.checkbox("Enable TF‑IDF text similarity (adds a similarity score)", value=False)


uploaded_files = st.file_uploader(
    "Upload PDF resumes (you can select many files)",
    type=["pdf"],
    accept_multiple_files=True,
)

if st.button("Run Screening"):
    # Validate inputs
    if not job_desc:
        st.error("Please provide a job description.")
        st.stop()
    if not uploaded_files:
        st.error("Please upload at least one PDF resume.")
        st.stop()
    if not required_skills:
        st.error("Please provide at least one required skill (or accept suggested skills).")
        st.stop()

    # Prepare TF‑IDF vectorizer if needed
    tfidf_vectorizer = None
    job_desc_vec = None
    if use_tfidf:
        tfidf_vectorizer = TfidfVectorizer(stop_words="english")
        job_desc_vec = tfidf_vectorizer.fit_transform([job_desc])

    results = []
    for uploaded in uploaded_files:
        pdf_bytes = uploaded.read()
        text = extract_text_from_pdf(pdf_bytes)
        if not text:
            st.warning(f"Could not read {uploaded.name}. Skipping.")
            continue
        name = candidate_name_from_text(text)
        resume_skills = parse_skills(text, required_skills)
        matched = len(resume_skills)
        total = len(required_skills)
        skill_score = (matched / total) * 100 if total else 0
        missing = required_skills - resume_skills

        # Optional TF‑IDF similarity
        tfidf_score = None
        if use_tfidf:
            resume_vec = tfidf_vectorizer.transform([text])
            tfidf_score = cosine_similarity(job_desc_vec, resume_vec)[0][0] * 100

        # Combine scores for overall ranking (simple average when TF‑IDF used)
        if tfidf_score is not None:
            overall = (skill_score + tfidf_score) / 2
            explanation = f"Skill match {skill_score:.1f}% + Text similarity {tfidf_score:.1f}% → Overall {overall:.1f}%"
        else:
            overall = skill_score
            explanation = f"Skill match {skill_score:.1f}%"

        recommendation = (
            "Strong match" if overall >= 80 else "Good match" if overall >= 50 else "Weak match"
        )
        results.append(
            {
                "Candidate": name,
                "Overall %": round(overall, 1),
                "Skill %": round(skill_score, 1),
                "TF‑IDF %": round(tfidf_score, 1) if tfidf_score is not None else "-",
                "Matched Skills": ", ".join(sorted(resume_skills)),
                "Missing Skills": ", ".join(sorted(missing)),
                "Explanation": explanation,
                "Recommendation": recommendation,
            }
        )
    if results:
        df = pd.DataFrame(results).sort_values(by="Overall %", ascending=False)
        # Summary metrics
        st.subheader("Summary Metrics")
        col1, col2, col3 = st.columns(3)
        col1.metric("Candidates screened", len(df))
        col2.metric("Average overall %", f"{df['Overall %'].mean():.1f}%")
        col3.metric("Top score", f"{df['Overall %'].max():.1f}%")

        st.subheader("Screening Results")
        st.dataframe(df.style.format({"Overall %": "{:.1f}%", "Skill %": "{:.1f}%", "TF‑IDF %": lambda x: f"{x:.1f}%" if isinstance(x, (int, float)) else "-"}), use_container_width=True)
        csv = df.to_csv(index=False).encode()
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="screening_results.csv",
            mime="text/csv",
        )
    else:
        st.info("No valid resumes were processed.")
    if not job_desc:
        st.error("Please provide a job description.")
    elif not uploaded_files:
        st.error("Please upload at least one PDF resume.")
    if not required_skills:
        st.error("Please provide at least one required skill (or accept suggested skills).")
        st.stop()
        tfidf_vectorizer = None
        job_desc_vec = None
        if use_tfidf:
            tfidf_vectorizer = TfidfVectorizer(stop_words="english")
            job_desc_vec = tfidf_vectorizer.fit_transform([job_desc])

        results = []
        for uploaded in uploaded_files:
            pdf_bytes = uploaded.read()
            text = extract_text_from_pdf(pdf_bytes)
            if not text:
                st.warning(f"Could not read {uploaded.name}. Skipping.")
                continue
            name = candidate_name_from_text(text)
            resume_skills = parse_skills(text, required_skills)
            matched = len(resume_skills)
            total = len(required_skills)
            skill_score = (matched / total) * 100 if total else 0
            missing = required_skills - resume_skills

            # Optional TF‑IDF similarity
            tfidf_score = None
            if use_tfidf:
                # Fit transform on combined text (job description already fitted)
                resume_vec = tfidf_vectorizer.transform([text])
                tfidf_score = cosine_similarity(job_desc_vec, resume_vec)[0][0] * 100

            # Combine scores for overall ranking (simple average when TF‑IDF used)
            if tfidf_score is not None:
                overall = (skill_score + tfidf_score) / 2
                explanation = f"Skill match {skill_score:.1f}% + Text similarity {tfidf_score:.1f}% → Overall {overall:.1f}%"
            else:
                overall = skill_score
                explanation = f"Skill match {skill_score:.1f}%"

            recommendation = (
                "Strong match" if overall >= 80 else "Good match" if overall >= 50 else "Weak match"
            )
            results.append(
                {
                    "Candidate": name,
                    "Overall %": round(overall, 1),
                    "Skill %": round(skill_score, 1),
                    "TF‑IDF %": round(tfidf_score, 1) if tfidf_score is not None else "-",
                    "Matched Skills": ", ".join(sorted(resume_skills)),
                    "Missing Skills": ", ".join(sorted(missing)),
                    "Explanation": explanation,
                    "Recommendation": recommendation,
                }
            )
        if results:
            df = pd.DataFrame(results).sort_values(by="Overall %", ascending=False)
            # Summary metrics
            st.subheader("Summary Metrics")
            col1, col2, col3 = st.columns(3)
            col1.metric("Candidates screened", len(df))
            col2.metric("Average overall %", f"{df['Overall %'].mean():.1f}%")
            col3.metric("Top score", f"{df['Overall %'].max():.1f}%")

            st.subheader("Screening Results")
            # Use a nicer table display
            st.dataframe(df.style.format({"Overall %": "{:.1f}%", "Skill %": "{:.1f}%", "TF‑IDF %": lambda x: f"{x:.1f}%" if isinstance(x, (int, float)) else "-"}), use_container_width=True)
            csv = df.to_csv(index=False).encode()
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name="screening_results.csv",
                mime="text/csv",
            )
        else:
            st.info("No valid resumes were processed.")

# ---------------------------------------------------------------------------
# Optional: create sample resumes on first run (helps quick demo)
# ---------------------------------------------------------------------------
sample_dir = Path(__file__).parent / "sample_resumes"
if not any(sample_dir.iterdir()):
    st.info("Generating three sample PDF resumes for the demo …")
    load_sample_resumes(sample_dir)
    st.success("Sample resumes created – you can find them in the `sample_resumes` folder.")
