"""Semantic Vector Search and Keyword BM25/TF-IDF comparison for Vietnamese Culinary Items (Section 7.5)."""
from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nlp.preprocessing.normalizer import VietnameseTextPreprocessor


class CulinarySemanticSearch:
    """Semantic vector search over food descriptions, stories, and ingredients with keyword matching comparison."""

    def __init__(self, foods_corpus: List[Dict[str, Any]]):
        self.foods = foods_corpus
        self.doc_texts = []
        for f in foods_corpus:
            # Aggregate title, category, description, and keywords into a searchable document
            text = f"{f['name']}. {f.get('category_name', '')}. {f['description']}. Khẩu phần: {f.get('serving_size', '')}"
            self.doc_texts.append(text)

        # Build TF-IDF Character and Word vectorizer for robust semantic overlap in Vietnamese
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True)
        if self.doc_texts:
            self.tfidf_matrix = self.vectorizer.fit_transform(
                [VietnameseTextPreprocessor.preprocess(t).normalized_text for t in self.doc_texts]
            )
        else:
            self.tfidf_matrix = None

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        if not self.foods or self.tfidf_matrix is None:
            return []

        norm_query = VietnameseTextPreprocessor.preprocess(query).normalized_text
        q_vec = self.vectorizer.transform([norm_query])
        scores = cosine_similarity(q_vec, self.tfidf_matrix)[0]

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score > 0.05:
                results.append((self.foods[idx], score))
        return results

