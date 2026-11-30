"""Experience and seniority level analysis module."""

import re
from typing import Dict, List, Optional


SENIORITY_KEYWORDS = {
    "Lead / Principal": [r"\blead\b", r"\bprincipal\b", r"\barchitect\b", r"\bhead of\b", r"\bdirector\b", r"\bmanager\b"],
    "Senior": [r"\bsenior\b", r"\bsr\.\b", r"\bsr\b"],
    "Mid-Level": [r"\bmid-level\b", r"\bmid level\b", r"\bintermediate\b", r"\bexperienced\b"],
    "Junior / Associate": [r"\bjunior\b", r"\bjr\.\b", r"\bjr\b", r"\bassociate\b", r"\bentry level\b", r"\bentry-level\b"],
    "Intern": [r"\bintern\b", r"\binternship\b", r"\btrainee\b", r"\bstudent\b"]
}

COMMON_JOB_TITLES = [
    "Machine Learning Engineer", "Data Scientist", "Data Analyst", "Software Engineer",
    "Frontend Developer", "Backend Developer", "Full Stack Developer", "DevOps Engineer",
    "Cloud Architect", "AI Researcher", "Research Intern", "AI Engineer",
    "Systems Engineer", "Database Administrator", "Product Manager", "QA Engineer"
]


def extract_years_of_experience(text: str) -> Optional[str]:
    """Extract explicitly stated years of experience using pattern recognition.
    
    Does NOT fabricate numbers. If not explicitly found, returns None.
    """
    if not text:
        return None

    # Matches patterns like: '5+ years of experience', '3 years of hands-on experience', 'over 4 years experience'
    patterns = [
        r"(?:over|around|more than|\+)?\s*(\d{1,2}(?:\.\d)?)\+?\s*years?(?:\s+(?:of\s+)?(?:hands-on\s+|work\s+|industry\s+|professional\s+)?experience)?",
        r"(\d{1,2}\+?)\s*yrs?\s+(?:of\s+)?exp(?:erience)?"
    ]

    for pat in patterns:
        match = re.search(pat, text, re.IGNORECASE)
        if match:
            num = match.group(1)
            # Sanity check: reasonable years of experience between 1 and 35
            try:
                val = float(num.replace("+", ""))
                if 0.5 <= val <= 40:
                    return f"{num}+ years" if "+" not in num else f"{num} years"
            except ValueError:
                continue

    return None


def extract_seniority_level(text: str) -> str:
    """Identify candidate seniority based on explicit title keywords.
    
    Returns 'Not determined' if no specific level is explicitly evident.
    """
    if not text:
        return "Not determined"

    lowered = text.lower()
    
    # Priority order: Lead -> Senior -> Mid -> Junior -> Intern
    for level, patterns in SENIORITY_KEYWORDS.items():
        for pat in patterns:
            if re.search(pat, lowered):
                return level

    return "Not determined"


def extract_job_titles(text: str) -> List[str]:
    """Detect mentioned common professional titles in the resume."""
    if not text:
        return []

    lowered = text.lower()
    found = []
    for title in COMMON_JOB_TITLES:
        pattern = r"(?<!\w)" + re.escape(title.lower()) + r"(?!\w)"
        if re.search(pattern, lowered):
            found.append(title)
            
    return found[:3]


def analyze_experience(text: str) -> Dict[str, str]:
    """Produce a structured, non-hallucinated summary of candidate experience."""
    years = extract_years_of_experience(text)
    seniority = extract_seniority_level(text)
    titles = extract_job_titles(text)

    years_display = years if years else "Not explicitly stated"
    titles_display = ", ".join(titles) if titles else "General technical role"

    return {
        "years": years_display,
        "seniority": seniority,
        "titles": titles_display,
        "summary": f"{seniority} level • {years_display} • Role: {titles_display}"
    }
