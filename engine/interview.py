"""Rule-based, offline AI-assisted technical interview question generator."""

from typing import Dict, List, Set


TECHNICAL_QUESTION_BANK: Dict[str, Dict[str, str]] = {
    "python": {
        "question": "How do you handle memory optimization and execution bottlenecks in Python (e.g. using generators, multiprocessing, or vectorization)?",
        "eval_hint": "Listen for understanding of GIL, generators, list comprehensions vs iterators, and memory profiling."
    },
    "machine learning": {
        "question": "How do you diagnose and mitigate overfitting versus underfitting when deploying a model to production?",
        "eval_hint": "Look for cross-validation, regularization (L1/L2), dropout, feature selection, and data augmentation methods."
    },
    "deep learning": {
        "question": "How do you select loss functions and monitor gradient stability during neural network training?",
        "eval_hint": "Check for knowledge of vanishing/exploding gradients, gradient clipping, Adam vs SGD optimizers, and learning rate scheduling."
    },
    "pandas": {
        "question": "What techniques do you employ in Pandas to avoid high-memory overhead and SettingWithCopy warnings during complex data wrangling?",
        "eval_hint": "Expect mention of .loc/.iloc, categorical data types, chunking with read_csv, and inplace operations."
    },
    "sql": {
        "question": "How do you optimize slow analytical queries on large relational tables, and how do indexing strategies affect write performance?",
        "eval_hint": "Listen for EXPLAIN/execution plans, B-tree vs hash indexes, composite keys, partitioning, and avoidance of full table scans."
    },
    "docker": {
        "question": "How do you design multi-stage Docker builds to keep production containers secure and lightweight?",
        "eval_hint": "Look for separating build dependencies from runtime environments, non-root user execution, and layer caching."
    },
    "aws": {
        "question": "How do you architect highly available, fault-tolerant applications on AWS while managing cloud infrastructure costs?",
        "eval_hint": "Listen for auto-scaling groups, multi-AZ deployment, S3 tiering, IAM least privilege, and serverless architectures."
    },
    "git": {
        "question": "How do you maintain a clean commit history and resolve complex branch conflicts in a collaborative CI/CD workflow?",
        "eval_hint": "Evaluate understanding of interactive rebase, squashing commits, pull request etiquette, and merge strategies."
    },
    "pytorch": {
        "question": "Can you describe the PyTorch computation graph lifecycle and how tensors are transferred across CUDA/CPU memory?",
        "eval_hint": "Expect discussion of autograd, torch.no_grad(), zero_grad(), and asynchronous CUDA tensor transfers."
    },
    "scikit-learn": {
        "question": "How do you construct robust scikit-learn Pipelines that prevent data leakage between training and validation splits?",
        "eval_hint": "Look for ColumnTransformer, Pipeline objects, and fitting transformers strictly on train splits."
    },
    "nlp": {
        "question": "What are the trade-offs between traditional TF-IDF/n-gram approaches and transformer-based semantic embeddings in text classification?",
        "eval_hint": "Listen for speed/compute requirements vs contextual understanding, word order sensitivity, and out-of-vocabulary handling."
    },
    "fastapi": {
        "question": "How do you take advantage of asynchronous request handling (async/await) and Pydantic validation in FastAPI for high-throughput endpoints?",
        "eval_hint": "Check understanding of asyncio event loops, blocking vs non-blocking I/O, and dependency injection."
    },
    "streamlit": {
        "question": "How do you manage session state and caching (@st.cache_data / @st.cache_resource) to maintain responsiveness in Streamlit apps?",
        "eval_hint": "Expect clear explanation of Streamlit's script rerun execution model and cache invalidation."
    },
    "excel": {
        "question": "How do you automate complex reporting workflows and maintain data validation integrity in Excel?",
        "eval_hint": "Listen for Power Query, dynamic array formulas, XLOOKUP/INDEX-MATCH, and data sanitization."
    },
    "tableau": {
        "question": "How do you optimize dashboard performance and design interactive calculated fields for executive audiences?",
        "eval_hint": "Look for Level of Detail (LOD) calculations, data extracts vs live connections, and reducing visual marks."
    }
}


def generate_interview_questions(
    candidate_name: str,
    matched_skills: Set[str],
    missing_skills: Set[str],
    job_description: str = "",
    limit: int = 5
) -> List[Dict[str, str]]:
    """Generate structured, role-relevant interview questions without external API costs or latency.
    
    Categorizes questions into:
    1. Core Technical Validation (verifying claimed strengths)
    2. Gap Assessment (exploring missing requirements)
    3. Architecture & Delivery (testing problem-solving in realistic scenarios)
    """
    questions: List[Dict[str, str]] = []

    # 1. Technical validation for top matched skills
    for skill in sorted(matched_skills):
        skill_lower = skill.lower()
        if skill_lower in TECHNICAL_QUESTION_BANK:
            bank_item = TECHNICAL_QUESTION_BANK[skill_lower]
            questions.append({
                "category": "Core Strength Validation",
                "skill": skill.capitalize(),
                "question": bank_item["question"],
                "eval_hint": bank_item["eval_hint"]
            })
            if len(questions) >= 3:
                break

    # If no bank match, generate a contextual strength question
    if not questions and matched_skills:
        primary_skill = sorted(matched_skills)[0].capitalize()
        questions.append({
            "category": "Core Strength Validation",
            "skill": primary_skill,
            "question": f"Can you walk us through a recent production project where you utilized {primary_skill}, focusing on technical challenges and architecture decisions?",
            "eval_hint": "Assess concrete hands-on contribution, depth of understanding, and measurable business impact."
        })

    # 2. Skill gap exploratory questions
    if missing_skills:
        gap_skill = sorted(missing_skills)[0].capitalize()
        questions.append({
            "category": "Skill Gap Exploration",
            "skill": gap_skill,
            "question": (
                f"Our stack requires {gap_skill}, which wasn't prominently identified in your resume. "
                f"Have you worked with {gap_skill} or equivalent technologies, and how do you approach rapidly mastering new tools?"
            ),
            "eval_hint": "Evaluate adaptability, learning speed, conceptual transfer from related tools, and honesty."
        })

    # 3. Architecture & engineering best practices
    questions.append({
        "category": "Architecture & Engineering Best Practices",
        "skill": "System Delivery",
        "question": (
            f"If selected for this role, how would you structure code reviews, testing, and continuous deployment "
            f"to ensure high software reliability across your team?"
        ),
        "eval_hint": "Look for unit testing discipline, automated linting, CI/CD pipelines, and proactive documentation."
    })

    return questions[:limit]
