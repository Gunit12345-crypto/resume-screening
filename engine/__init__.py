"""TalentLens Modular Screening Engine."""

from engine.extractor import (
    extract_pdf_text,
    extract_pdf_text_with_metadata,
    candidate_name,
    extract_contact_info,
    is_ocr_available,
    get_ocr_engine_info,
)
from engine.matcher import suggest_skills, expand_aliases, match_skills, highlight_skills_in_text, SKILL_DICTIONARY
from engine.nlp import TextSimilarityEngine, compute_tfidf_similarity
from engine.experience import analyze_experience, extract_years_of_experience, extract_seniority_level
from engine.interview import generate_interview_questions
from engine.scoring import process_candidates, calculate_overall_score, get_recommendation, compute_skill_score
from engine.visualizer import (
    create_ranking_chart,
    create_recommendation_donut,
    create_skill_frequency_chart,
    create_score_scatter_chart,
    create_candidate_comparison_radar
)

__all__ = [
    "extract_pdf_text",
    "extract_pdf_text_with_metadata",
    "candidate_name",
    "extract_contact_info",
    "is_ocr_available",
    "get_ocr_engine_info",
    "suggest_skills",
    "expand_aliases",
    "match_skills",
    "highlight_skills_in_text",
    "SKILL_DICTIONARY",
    "TextSimilarityEngine",
    "compute_tfidf_similarity",
    "analyze_experience",
    "extract_years_of_experience",
    "extract_seniority_level",
    "generate_interview_questions",
    "process_candidates",
    "calculate_overall_score",
    "get_recommendation",
    "compute_skill_score",
    "create_ranking_chart",
    "create_recommendation_donut",
    "create_skill_frequency_chart",
    "create_score_scatter_chart",
    "create_candidate_comparison_radar",
]
