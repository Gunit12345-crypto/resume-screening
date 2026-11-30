"""Skill detection, regex matching, alias expansion, and text highlighting."""

import html
import re
from typing import Dict, List, Set, Tuple


SKILL_DICTIONARY: Set[str] = {
    # Programming & Scripting
    "python", "java", "c++", "c#", "c", "golang", "go", "rust", "ruby", "php",
    "javascript", "typescript", "scala", "r", "swift", "kotlin", "bash", "shell",
    
    # Data Science & Machine Learning
    "machine learning", "deep learning", "natural language processing", "nlp",
    "computer vision", "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch",
    "keras", "xgboost", "lightgbm", "opencv", "statistics", "data analysis",
    "data visualization", "matplotlib", "seaborn", "scipy", "llm", "genai",
    "prompt engineering", "langchain", "transformers", "huggingface",
    
    # Databases & Big Data
    "sql", "mysql", "postgresql", "mongodb", "sqlite", "redis", "elasticsearch",
    "cassandra", "snowflake", "bigquery", "spark", "hadoop", "kafka", "dbt",
    
    # Cloud & DevOps
    "aws", "amazon web services", "azure", "google cloud", "gcp", "docker",
    "kubernetes", "k8s", "git", "github", "gitlab", "ci/cd", "terraform",
    "linux", "ansible", "jenkins",
    
    # Web & Frameworks
    "fastapi", "flask", "django", "streamlit", "react", "vue", "angular",
    "next.js", "node.js", "html", "css", "rest api", "graphql", "tailwind",
    
    # Business Intelligence & Other
    "tableau", "power bi", "excel", "jira", "agile", "scrum", "project management",
    "communication", "leadership", "problem solving"
}

ALIASES: Dict[str, str] = {
    "ml": "machine learning",
    "nlp": "natural language processing",
    "sklearn": "scikit-learn",
    "js": "javascript",
    "ts": "typescript",
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "gcp": "google cloud",
    "tf": "tensorflow",
    "reactjs": "react",
    "nodejs": "node.js"
}


def expand_aliases(skills: Set[str]) -> Set[str]:
    """Expand skill aliases into their canonical and alternate forms."""
    cleaned = {s.strip().lower() for s in skills if s.strip()}
    expanded = set(cleaned)
    for skill in cleaned:
        if skill in ALIASES:
            expanded.add(ALIASES[skill])
        for alias, canonical in ALIASES.items():
            if skill == canonical:
                expanded.add(alias)
    return expanded


def build_skill_regex(skill: str) -> str:
    """Construct precise word boundary regex preventing false substring and sub-symbol matches."""
    s = skill.lower().strip()
    if s == "c":
        # Disallow C matching inside C++ or C#
        return r"(?<![a-zA-Z0-9_])c(?![+#a-zA-Z0-9_])"
    elif s == "r":
        return r"(?<![a-zA-Z0-9_])r(?![+#a-zA-Z0-9_])"
    else:
        return r"(?<![a-zA-Z0-9_])" + re.escape(s) + r"(?![a-zA-Z0-9_])"


def suggest_skills(job_description: str) -> Set[str]:
    """Detect skills automatically from a job description text."""
    if not job_description or not job_description.strip():
        return set()

    lowered = job_description.lower()
    found: Set[str] = set()

    for skill in SKILL_DICTIONARY:
        pattern = build_skill_regex(skill)
        if re.search(pattern, lowered):
            found.add(skill)

    for alias, canonical in ALIASES.items():
        pattern = build_skill_regex(alias)
        if re.search(pattern, lowered):
            found.add(canonical)

    return found


def match_skills(text: str, required_skills: Set[str]) -> Set[str]:
    """Find which required skills are mentioned in the candidate resume text."""
    if not text or not required_skills:
        return set()

    lowered = text.lower()
    matched: Set[str] = set()

    for skill in required_skills:
        skill_lower = skill.lower().strip()
        pattern = build_skill_regex(skill_lower)
        if re.search(pattern, lowered):
            matched.add(skill)
        elif skill_lower in ALIASES:
            alias_pattern = build_skill_regex(ALIASES[skill_lower])
            if re.search(alias_pattern, lowered):
                matched.add(skill)

    return matched


def highlight_skills_in_text(text: str, matched_skills: Set[str]) -> str:
    """Generate safe HTML highlighting matched skills with clean emerald badges."""
    if not text:
        return "<p class='text-muted'>No resume text available.</p>"

    escaped = html.escape(text)

    # Sort skills by length descending to match longer multi-word phrases first
    sorted_skills = sorted(matched_skills, key=len, reverse=True)

    for skill in sorted_skills:
        pattern = re.compile(r"(?<!\w)(" + re.escape(skill) + r")(?!\w)", re.IGNORECASE)
        replacement = (
            r"<mark style='background-color: #dbeafe; color: #1e40af; "
            r"padding: 2px 6px; border-radius: 4px; font-weight: 600;'>\1</mark>"
        )
        escaped = pattern.sub(replacement, escaped)

    # Convert line breaks to HTML breaks
    formatted = escaped.replace("\n", "<br>")
    return f"<div style='font-family: monospace; font-size: 0.88rem; line-height: 1.6; color: #1e293b; max-height: 400px; overflow-y: auto; background: #f8fafc; padding: 16px; border-radius: 8px; border: 1px solid #e2e8f0;'>{formatted}</div>"
