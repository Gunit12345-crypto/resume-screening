"""Automated Test Suite for TalentLens Resume Screening Engine.

Tests all core backend services, NLP vectorization, edge cases,
experience extraction, interview questions, and CSV serialization.
"""

import io
import os
import sys
import pathlib

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from engine.extractor import (
    extract_pdf_text,
    extract_pdf_text_with_metadata,
    candidate_name,
    extract_contact_info,
    is_ocr_available,
    get_ocr_engine_info,
)
from engine.matcher import suggest_skills, expand_aliases, match_skills, highlight_skills_in_text
from engine.nlp import TextSimilarityEngine, compute_tfidf_similarity
from engine.experience import analyze_experience, extract_years_of_experience, extract_seniority_level
from engine.interview import generate_interview_questions
from engine.scoring import (
    compute_skill_score,
    get_recommendation,
    calculate_overall_score,
    process_candidates
)
from engine.visualizer import (
    create_ranking_chart,
    create_recommendation_donut,
    create_skill_frequency_chart,
    create_score_scatter_chart,
    create_candidate_comparison_radar
)


def test_empty_and_invalid_inputs():
    """Verify engine handles empty or corrupt inputs gracefully without crashing."""
    assert extract_pdf_text(b"") == ""
    assert extract_pdf_text(b"Not a valid pdf format") == ""
    assert candidate_name("") == "Unknown Candidate"
    assert suggest_skills("") == set()
    assert match_skills("", {"python"}) == set()
    assert match_skills("Some text", set()) == set()
    assert compute_skill_score(0, 0) == 0.0
    assert calculate_overall_score(0.0, None) == 0.0


def test_alias_expansion():
    """Ensure aliases expand to both canonical and shorthand forms."""
    expanded = expand_aliases({"ml", "k8s", "sklearn", "python"})
    assert "machine learning" in expanded
    assert "kubernetes" in expanded
    assert "scikit-learn" in expanded
    assert "python" in expanded


def test_skill_suggestion_from_job_description():
    """Test skill extraction from job description text."""
    desc = "We need a Senior Python Developer with Docker, AWS, PostgreSQL, and Machine Learning expertise."
    suggested = suggest_skills(desc)
    assert "python" in suggested
    assert "docker" in suggested
    assert "aws" in suggested
    assert "postgresql" in suggested
    assert "machine learning" in suggested


def test_regex_word_boundary_matching():
    """Ensure skills match whole words only, avoiding substring false positives."""
    text = "The candidate loves cats and knows JavaScript and C++ programming."
    # 'c' should not match inside 'cats'
    # 'java' should not match inside 'JavaScript'
    matched = match_skills(text, {"c", "java", "javascript", "c++"})
    assert "javascript" in matched
    assert "c++" in matched
    assert "c" not in matched
    assert "java" not in matched


def test_tfidf_text_similarity():
    """Test TF-IDF vectorization and cosine similarity."""
    engine = TextSimilarityEngine()
    job_desc = "Machine learning engineer building deep learning models in Python and PyTorch."
    assert engine.fit_job_description(job_desc) is True

    # High relevance text
    sim_high = engine.calculate_similarity("Deep learning expert with Python and PyTorch model building experience.")
    # Low relevance text
    sim_low = engine.calculate_similarity("Experienced chef managing restaurant kitchen inventory.")

    assert sim_high > sim_low
    assert 0.0 <= sim_high <= 100.0
    assert 0.0 <= sim_low <= 100.0


def test_experience_and_seniority_analysis():
    """Test seniority and experience extraction (Feature C)."""
    text_sr = "Aarav Sharma\nSenior Data Scientist with 5+ years of experience in ML."
    exp_sr = analyze_experience(text_sr)
    assert exp_sr["seniority"] == "Senior"
    assert exp_sr["years"] == "5+ years"

    text_jr = "Rohan Verma\nJunior Frontend Developer with 1 year of experience."
    exp_jr = analyze_experience(text_jr)
    assert exp_jr["seniority"] == "Junior / Associate"
    assert "1" in exp_jr["years"]

    text_unspecified = "Plain text without any explicit years or titles."
    exp_unspecified = analyze_experience(text_unspecified)
    assert exp_unspecified["seniority"] == "Not determined"
    assert exp_unspecified["years"] == "Not explicitly stated"


def test_interview_question_generator():
    """Test targeted interview question generator (Feature D)."""
    questions = generate_interview_questions(
        candidate_name="Aarav Sharma",
        matched_skills={"python", "machine learning", "docker"},
        missing_skills={"aws", "kubernetes"},
        job_description="ML engineer position"
    )
    assert len(questions) >= 3
    # Check that both strength verification and gap exploration questions exist
    categories = [q["category"] for q in questions]
    assert any("Strength" in cat for cat in categories)
    assert any("Gap" in cat for cat in categories)
    assert any("Architecture" in cat for cat in categories)


def test_resume_skill_highlighting():
    """Test HTML highlighting generator (Feature B)."""
    text = "Candidate is skilled in Python and SQL."
    html_out = highlight_skills_in_text(text, {"python", "sql"})
    assert "<mark" in html_out
    assert "Python" in html_out or "python" in html_out
    assert "SQL" in html_out or "sql" in html_out


def test_scoring_weights_and_recommendations():
    """Test composite scoring and recommendation thresholds."""
    # 80%+ is Strong Match
    score_strong = calculate_overall_score(90.0, 80.0, weight_skill=0.6, weight_tfidf=0.4)
    assert score_strong >= 80.0
    assert get_recommendation(score_strong) == "Strong Match"

    # 50% - 79% is Good Match
    score_good = calculate_overall_score(60.0, 50.0, weight_skill=0.6, weight_tfidf=0.4)
    assert 50.0 <= score_good < 80.0
    assert get_recommendation(score_good) == "Good Match"

    # < 50% is Needs Review
    score_low = calculate_overall_score(20.0, 10.0, weight_skill=0.6, weight_tfidf=0.4)
    assert score_low < 50.0
    assert get_recommendation(score_low) == "Needs Review"


def test_end_to_end_sample_resumes_processing():
    """Test processing all 6 sample PDF resumes with candidate ranking and CSV export."""
    sample_dir = pathlib.Path(__file__).parent.parent / "sample_resumes"
    assert sample_dir.exists(), "sample_resumes directory must exist"

    sample_files = list(sample_dir.glob("*.pdf"))
    assert len(sample_files) >= 3, "At least 3 sample resumes should be present"

    resumes = [{"name": p.name, "content": p.read_bytes()} for p in sample_files]

    job_desc = "Looking for a Machine Learning Engineer with Python, SQL, Pandas, Git, and Machine Learning."
    required_skills = {"python", "sql", "pandas", "git", "machine learning"}

    df = process_candidates(
        resumes=resumes,
        job_description=job_desc,
        required_skills=required_skills,
        use_tfidf=True,
        weight_skill=0.6,
        weight_tfidf=0.4
    )

    assert not df.empty
    assert len(df) == len(resumes)
    assert "Overall Score" in df.columns
    assert "Recommendation" in df.columns
    assert "Seniority" in df.columns
    assert "Experience" in df.columns

    # Verify ranking order is descending
    scores = df["Overall Score"].tolist()
    assert scores == sorted(scores, reverse=True)

    # Test Candidate Comparison Radar (Feature A)
    radar_fig = create_candidate_comparison_radar(df.head(3), total_required_skills=5)
    assert radar_fig is not None

    # Test CSV Export formatting
    export_df = df.drop(columns=["Candidate_Unique", "Resume Text"]).copy()
    export_df["Matched Skills"] = export_df["Matched Skills"].apply(lambda s: ", ".join(s))
    export_df["Missing Skills"] = export_df["Missing Skills"].apply(lambda s: ", ".join(s))
    csv_str = export_df.to_csv(index=False)
    assert "Candidate,Filename,Overall Score" in csv_str
    assert "Aarav Sharma" in csv_str


def test_ocr_fallback_on_scanned_pdf():
    """Verify that OCR fallback extracts text from scanned PDFs (abc.pdf) and integrates into screening."""
    abc_path = pathlib.Path(__file__).parent.parent / "sample_resumes" / "abc.pdf"
    if not abc_path.exists():
        downloads_path = pathlib.Path("/Users/gunitbatra/Downloads/abc.pdf")
        if downloads_path.exists():
            abc_path = downloads_path

    assert abc_path.exists(), "abc.pdf must exist for OCR regression test"
    pdf_bytes = abc_path.read_bytes()

    # Step 1: Verify extraction metadata and OCR trigger
    meta = extract_pdf_text_with_metadata(pdf_bytes)
    assert meta["method"] == "OCR", f"Expected OCR extraction method, got {meta['method']}"
    assert meta["pages"] == 1, f"Expected 1 page, got {meta['pages']}"
    assert meta["char_count"] > 500, f"Expected > 500 characters, got {meta['char_count']}"
    assert "AARAV" in meta["text"].upper(), "Expected candidate name AARAV in OCR extracted text"

    # Step 2: Verify candidate name heuristic
    name = candidate_name(meta["text"])
    assert "AARAV DESHMUKH" in name.upper(), f"Expected Aarav Deshmukh, got {name}"

    # Step 3: Run full screening pipeline on abc.pdf
    resumes = [{"name": "abc.pdf", "content": pdf_bytes}]
    job_desc = "Chemical engineer with experience in process optimization, chemical safety, laboratory analysis, and communication."
    required_skills = {"process optimization", "chemical safety", "analysis", "communication"}

    df = process_candidates(
        resumes=resumes,
        job_description=job_desc,
        required_skills=required_skills,
        use_tfidf=True,
        weight_skill=0.6,
        weight_tfidf=0.4
    )

    assert not df.empty, "Screening dataframe must not be empty for abc.pdf"
    row = df.iloc[0]
    assert "AARAV DESHMUKH" in row["Candidate"].upper()
    assert row["Extraction Method"] == "OCR"
    assert row["Pages"] == 1
    assert row["Char Count"] > 500
    assert row["Overall Score"] > 0
    assert row["Recommendation"] in ["Strong Match", "Good Match", "Needs Review"]
    print(f"✓ OCR Regression Test passed: {row['Candidate']} processed via {row['Extraction Method']} (Score: {row['Overall Score']}%, {row['Recommendation']})")


if __name__ == "__main__":
    test_empty_and_invalid_inputs()
    test_alias_expansion()
    test_skill_suggestion_from_job_description()
    test_regex_word_boundary_matching()
    test_tfidf_text_similarity()
    test_experience_and_seniority_analysis()
    test_interview_question_generator()
    test_resume_skill_highlighting()
    test_scoring_weights_and_recommendations()
    test_end_to_end_sample_resumes_processing()
    test_ocr_fallback_on_scanned_pdf()
    print("All 11 automated test suites passed successfully!")
