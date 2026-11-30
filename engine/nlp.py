"""Natural Language Processing (NLP) service for text relevance and TF-IDF similarity."""

from typing import List, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TextSimilarityEngine:
    """Computes TF-IDF vector representations and cosine similarity."""

    def __init__(self, stop_words: str = "english"):
        self.stop_words = stop_words
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.job_vector = None
        self.is_ready = False

    def fit_job_description(self, job_description: str) -> bool:
        """Fit the vectorizer on the job description.
        
        Returns True if successful, False if text has no usable vocabulary.
        """
        if not job_description or not job_description.strip():
            self.is_ready = False
            return False

        try:
            self.vectorizer = TfidfVectorizer(
                stop_words=self.stop_words,
                ngram_range=(1, 2),  # unigrams and bigrams for better contextual matching
                max_features=5000
            )
            self.job_vector = self.vectorizer.fit_transform([job_description.strip()])
            self.is_ready = True
            return True
        except ValueError:
            self.is_ready = False
            return False

    def calculate_similarity(self, resume_text: str) -> float:
        """Calculate cosine similarity percentage (0.0 to 100.0) between resume and job description."""
        if not self.is_ready or not self.vectorizer or not resume_text or not resume_text.strip():
            return 0.0

        try:
            resume_vector = self.vectorizer.transform([resume_text.strip()])
            score = float(cosine_similarity(self.job_vector, resume_vector)[0][0] * 100.0)
            return max(0.0, min(100.0, score))
        except Exception:
            return 0.0


def compute_tfidf_similarity(job_description: str, resume_texts: List[str]) -> List[float]:
    """Convenience function to compute TF-IDF similarity for a list of resume texts."""
    engine = TextSimilarityEngine()
    if not engine.fit_job_description(job_description):
        return [0.0] * len(resume_texts)

    return [engine.calculate_similarity(text) for text in resume_texts]
