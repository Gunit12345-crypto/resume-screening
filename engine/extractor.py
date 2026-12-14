"""PDF extraction and text preprocessing service with automatic OCR fallback."""

import io
import os
import re
import shutil
from typing import Any, Dict, Optional, Tuple

import pymupdf as fitz
from PIL import Image


def get_tesseract_cmd() -> Optional[str]:
    """Find and configure tesseract executable path across platforms."""
    # Check if tesseract is in PATH
    cmd = shutil.which("tesseract")
    if cmd:
        return cmd

    # Common macOS, Linux, and Windows fallback paths
    candidate_paths = [
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/usr/bin/tesseract",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for p in candidate_paths:
        if os.path.exists(p) and os.access(p, os.X_OK):
            return p
    return None


def is_ocr_available() -> bool:
    """Check if pytesseract and Tesseract OCR engine are discoverable and operational."""
    try:
        import pytesseract
        cmd = get_tesseract_cmd()
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd
            ver = pytesseract.get_tesseract_version()
            return bool(ver)
    except Exception:
        return False
    return False


def get_ocr_engine_info() -> Dict[str, Any]:
    """Return status and version of Tesseract OCR engine."""
    cmd = get_tesseract_cmd()
    if not cmd:
        return {"available": False, "version": None, "path": None}
    try:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = cmd
        ver = str(pytesseract.get_tesseract_version())
        return {"available": True, "version": ver, "path": cmd}
    except Exception as exc:
        return {"available": False, "version": None, "path": cmd, "error": str(exc)}


def extract_pdf_text_with_metadata(pdf_bytes: bytes) -> Dict[str, Any]:
    """Extract plain text from PDF bytes with automatic OCR fallback for scanned documents.

    Workflow:
    1. Attempts native PyMuPDF digital text extraction.
    2. If text is empty or minimal (< 30 characters), triggers OCR fallback.
    3. Renders each PDF page to an image and runs pytesseract.image_to_string.
    4. Returns text, extraction method ('Standard' vs 'OCR'), page count, and character count.
    """
    if not pdf_bytes:
        return {
            "text": "",
            "method": "None",
            "pages": 0,
            "char_count": 0,
            "is_scanned": False,
        }

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            page_count = len(doc)
            digital_pages = []
            for page in doc:
                text = page.get_text()
                if text:
                    digital_pages.append(text)
            digital_text = "\n".join(digital_pages).strip()

            # If digital text exists and has substantial content, return standard extraction
            if len(digital_text) >= 30:
                return {
                    "text": digital_text,
                    "method": "Standard",
                    "pages": page_count,
                    "char_count": len(digital_text),
                    "is_scanned": False,
                }

            # Otherwise, document is scanned or raster-only: invoke OCR fallback
            ocr_text = _run_ocr_fallback(doc)
            if ocr_text:
                return {
                    "text": ocr_text,
                    "method": "OCR",
                    "pages": page_count,
                    "char_count": len(ocr_text),
                    "is_scanned": True,
                }

            # Fallback to whatever digital text was extracted (even if minimal)
            return {
                "text": digital_text,
                "method": "Standard" if digital_text else "None",
                "pages": page_count,
                "char_count": len(digital_text),
                "is_scanned": False,
            }
    except Exception:
        return {
            "text": "",
            "method": "None",
            "pages": 0,
            "char_count": 0,
            "is_scanned": False,
        }


def _run_ocr_fallback(doc: fitz.Document) -> str:
    """Render each page of a PyMuPDF document to an image and perform OCR using pytesseract."""
    try:
        import pytesseract

        cmd = get_tesseract_cmd()
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd

        ocr_pages = []
        for page in doc:
            try:
                # Render page at 200 DPI for high OCR accuracy and fast processing
                pix = page.get_pixmap(dpi=200)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                page_text = pytesseract.image_to_string(img)
                if page_text and page_text.strip():
                    ocr_pages.append(page_text.strip())
            except Exception:
                continue

        return "\n\n".join(ocr_pages).strip()
    except Exception:
        return ""


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract plain text from PDF bytes.
    
    Seamlessly uses standard PyMuPDF extraction for digital PDFs,
    and falls back to Tesseract OCR for scanned or image-based PDFs.
    """
    result = extract_pdf_text_with_metadata(pdf_bytes)
    return result["text"]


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
