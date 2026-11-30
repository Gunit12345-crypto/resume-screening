import os
import pathlib
import base64
import pymupdf as fitz

# Simple function to create a PDF with a given name and some placeholder text
def create_pdf(name: str, text: str, output_path: pathlib.Path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), f"{name}\n{text}")
    doc.save(str(output_path))
    doc.close()

samples = [
    ("Alice_Smith.pdf", "Software Engineer with Python, Pandas, Streamlit"),
    ("Bob_Johnson.pdf", "Data Analyst skilled in Excel, SQL, Tableau"),
    ("Carol_Davis.pdf", "AI Research Intern experienced with Python, PyTorch, Deep Learning"),
]

out_dir = pathlib.Path(__file__).parent / "sample_resumes"
out_dir.mkdir(parents=True, exist_ok=True)

for filename, txt in samples:
    path = out_dir / filename
    if not path.exists():
        create_pdf(filename.replace('.pdf', '').replace('_', ' '), txt, path)
        print(f"Created {path}")
    else:
        print(f"{path} already exists")
