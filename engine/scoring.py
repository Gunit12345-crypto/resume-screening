"""Scoring algorithms, weighted composite index, and recommendation engine."""

from typing import Dict, List, Optional, Set
import pandas as pd

from engine.extractor import candidate_name, extract_pdf_text, extract_pdf_text_with_metadata
from engine.matcher import match_skills
from engine.nlp import TextSimilarityEngine
from engine.experience import analyze_experience


def compute_skill_score(matched_count: int, required_count: int) -> float:
    """Calculate skill coverage percentage (0.0 to 100.0)."""
    if required_count <= 0:
        return 0.0
    return round(min(100.0, (matched_count / required_count) * 100.0), 1)


def get_recommendation(overall_score: float) -> str:
    """Classify candidates into standard screening recommendations."""
    if overall_score >= 80.0:
        return "Strong Match"
    elif overall_score >= 50.0:
        return "Good Match"
    else:
        return "Needs Review"


def calculate_overall_score(
    skill_score: float,
    tfidf_score: Optional[float],
    weight_skill: float = 0.6,
    weight_tfidf: float = 0.4
) -> float:
    """Compute weighted composite score combining Skill Match and TF-IDF Similarity.
    
    If TF-IDF is not available, defaults to 100% skill match score.
    """
    if tfidf_score is None:
        return round(skill_score, 1)

    # Normalize weights
    total_weight = weight_skill + weight_tfidf
    if total_weight <= 0:
        w_s, w_t = 0.5, 0.5
    else:
        w_s = weight_skill / total_weight
        w_t = weight_tfidf / total_weight

    composite = (skill_score * w_s) + (tfidf_score * w_t)
    return round(min(100.0, max(0.0, composite)), 1)


def process_candidates(
    resumes: List[Dict[str, bytes]],
    job_description: str,
    required_skills: Set[str],
    use_tfidf: bool = True,
    weight_skill: float = 0.6,
    weight_tfidf: float = 0.4
) -> pd.DataFrame:
    """Complete candidate processing pipeline.
    
    Takes in-memory resume bytes, extracts text, calculates skill matches,
    performs TF-IDF text similarity, extracts experience signals, and ranks candidates.
    """
    records = []
    seen_filenames = set()

    # Initialize TF-IDF engine if enabled
    tfidf_engine = TextSimilarityEngine()
    tfidf_ready = False
    if use_tfidf and job_description.strip():
        tfidf_ready = tfidf_engine.fit_job_description(job_description)

    for item in resumes:
        filename = item["name"]
        content = item["content"]

        if filename in seen_filenames:
            continue
        seen_filenames.add(filename)

        meta = extract_pdf_text_with_metadata(content)
        text = meta["text"]
        if not text:
            continue

        name = candidate_name(text)
        matched = match_skills(text, required_skills)
        missing = required_skills - matched

        skill_score = compute_skill_score(len(matched), len(required_skills))
        tfidf_score = tfidf_engine.calculate_similarity(text) if tfidf_ready else None

        overall = calculate_overall_score(
            skill_score=skill_score,
            tfidf_score=tfidf_score,
            weight_skill=weight_skill,
            weight_tfidf=weight_tfidf
        )

        exp_data = analyze_experience(text)

        records.append({
            "Candidate": name,
            "Filename": filename,
            "Overall Score": overall,
            "Skill Match": skill_score,
            "TF-IDF Similarity": tfidf_score,
            "Matched Skills": sorted(matched),
            "Missing Skills": sorted(missing),
            "Recommendation": get_recommendation(overall),
            "Seniority": exp_data["seniority"],
            "Experience": exp_data["years"],
            "Detected Titles": exp_data["titles"],
            "Extraction Method": meta["method"],
            "Pages": meta["pages"],
            "Char Count": meta["char_count"],
            "Resume Text": text
        })

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    # Ensure unique candidate names in case multiple files have the same candidate title
    df["Candidate_Unique"] = df.apply(
        lambda r: f"{r['Candidate']} ({r['Filename']})" if (df["Candidate"] == r["Candidate"]).sum() > 1 else r["Candidate"],
        axis=1
    )
    df = df.sort_values("Overall Score", ascending=False).reset_index(drop=True)
    return df
