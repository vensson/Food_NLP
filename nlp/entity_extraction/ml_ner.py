"""Supervised Sequence Labeling / BIO Token Classification for Vietnamese Culinary NER (Section 7.3)."""
import os
import joblib
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report


class MLSequenceNERModel:
    """Supervised token-level sequence classifier for culinary entity extraction using sliding window features.
    
    BIO Tags:
    O, B-FOOD_NAME, I-FOOD_NAME, B-PRICE, I-PRICE, B-STYLE, I-STYLE,
    B-DIET, I-DIET, B-SPICY, I-SPICY, B-ING, I-ING, B-QTY, B-PERSON
    """

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self.vectorizer = DictVectorizer(sparse=True)
        self.classifier = LogisticRegression(max_iter=300, C=1.5, solver="lbfgs")
        self.is_trained = False
        if model_path and os.path.exists(model_path):
            self.load(model_path)

    def _word_features(self, tokens: List[str], i: int) -> Dict[str, Any]:
        word = tokens[i]
        features = {
            "bias": 1.0,
            "word.lower()": word.lower(),
            "word.isdigit()": word.isdigit(),
            "word.len": len(word),
            "word.is_currency_suffix": word.lower() in {"k", "đồng", "đ", "nghìn", "ngàn"},
        }
        if i > 0:
            prev_word = tokens[i - 1]
            features.update({
                "-1:word.lower()": prev_word.lower(),
                "-1:word.isdigit()": prev_word.isdigit(),
            })
        else:
            features["BOS"] = True

        if i < len(tokens) - 1:
            next_word = tokens[i + 1]
            features.update({
                "+1:word.lower()": next_word.lower(),
                "+1:word.isdigit()": next_word.isdigit(),
            })
        else:
            features["EOS"] = True

        return features

    def _sent2features(self, tokens: List[str]) -> List[Dict[str, Any]]:
        return [self._word_features(tokens, i) for i in range(len(tokens))]

    def fit(self, sents_tokens: List[List[str]], sents_tags: List[List[str]]) -> None:
        X_features: List[Dict[str, Any]] = []
        y_labels: List[str] = []

        for tokens, tags in zip(sents_tokens, sents_tags):
            feats = self._sent2features(tokens)
            X_features.extend(feats)
            y_labels.extend(tags)

        X_vec = self.vectorizer.fit_transform(X_features)
        self.classifier.fit(X_vec, y_labels)
        self.is_trained = True

    def predict_sentence_tags(self, tokens: List[str]) -> List[str]:
        if not self.is_trained:
            return ["O"] * len(tokens)
        feats = self._sent2features(tokens)
        X_vec = self.vectorizer.transform(feats)
        return list(self.classifier.predict(X_vec))

    def extract_entities(self, tokens: List[str]) -> Dict[str, Any]:
        tags = self.predict_sentence_tags(tokens)
        extracted: Dict[str, Any] = {}
        
        current_type = None
        current_span: List[str] = []

        for tok, tag in zip(tokens, tags):
            if tag.startswith("B-"):
                if current_type:
                    extracted[current_type.lower()] = " ".join(current_span)
                current_type = tag[2:]
                current_span = [tok]
            elif tag.startswith("I-") and current_type == tag[2:]:
                current_span.append(tok)
            else:
                if current_type:
                    extracted[current_type.lower()] = " ".join(current_span)
                    current_type = None
                    current_span = []

        if current_type:
            extracted[current_type.lower()] = " ".join(current_span)

        return extracted

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "classifier": self.classifier, "is_trained": self.is_trained}, filepath)

    def load(self, filepath: str) -> None:
        data = joblib.load(filepath)
        self.vectorizer = data["vectorizer"]
        self.classifier = data["classifier"]
        self.is_trained = data["is_trained"]

