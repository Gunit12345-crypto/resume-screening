"""PDF extraction and text preprocessing service."""

import re
from typing import Dict, Optional
import pymupdf as fitz


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract plain text from PDF bytes using PyMuPDF.
    
    Returns an empty string if the file is empty, encrypted, scanned, or corrupted.
    """
    if not pdf_bytes:
        return ""
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            pages_text = []
            for page in doc:
                text = page.get_text()
                if text:
                    pages_text.append(text)
            return "\n".join(pages_text).strip()
    except Exception:
        return ""


def candidate_name(text: str) -> str:
    """Extract the candidate's name using heuristics.
    
    1. Looks for explicit 'Name: <Candidate Name>' labels in early lines.
    2. Falls back to the first non-header, non-contact line of text.
    """
    if not text:
        return "Unknown Candidate"

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    
    # Check for explicit label
    for line in lines[:15]:
        match = re.match(r"^(?:name\s*[:\-]\s*)([^\n,]+)", line, re.IGNORECASE)
        if match:
            extracted = match.group(1).strip()
            if len(extracted) > 2:
                return extracted[:80]

    # Skip generic header words and contact details
    skip_headers = {
        "resume", "curriculum vitae", "cv", "profile", "bio", "contact",
        "personal information", "experience", "education", "summary",
        "skills", "projects", "work experience"
    }

    for line in lines[:10]:
        lower = line.lower()
        if lower in skip_headers:
            continue
        if "@" in line or re.search(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b", line):
            continue
        if len(line) > 70 or len(line) < 2:
            continue
        # Check if line looks like a valid title or name (letters and spaces)
        if re.match(r"^[A-Za-z\s.'\-]+$", line):
            return line[:80]

    return lines[0][:80] if lines else "Unknown Candidate"


def extract_contact_info(text: str) -> Dict[str, Optional[str]]:
    """Extract email and phone number if present in resume text."""
    email_match = re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", text)
    phone_match = re.search(r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", text)
    
    return {
        "email": email_match.group(0) if email_match else None,
        "phone": phone_match.group(0) if phone_match else None
    }
