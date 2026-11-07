"""Intent Classifier supporting Baseline (TF-IDF + SVM / Logistic Regression) & Multi-intent detection (Section 7.2)."""
import os
import joblib
from typing import List, Tuple, Dict, Any, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from nlp.preprocessing.normalizer import VietnameseTextPreprocessor

ALL_INTENTS = [
    "GREETING",
    "GOODBYE",
    "FIND_FOOD",
    "ASK_PRICE",
    "ASK_INGREDIENTS",
    "ASK_DESCRIPTION",
    "ASK_SPICY_LEVEL",
    "ASK_FOOD_CATEGORY",
    "ASK_AVAILABILITY",
    "ASK_ALLERGENS",
    "RECOMMEND_FOOD",
    "RECOMMEND_COMBO",
    "ADD_TO_CART",
    "REMOVE_FROM_CART",
    "VIEW_CART",
    "CREATE_ORDER",
    "TRACK_ORDER",
    "ASK_RESTAURANT_INFO",
    "UNKNOWN",
]


class IntentClassifier:
    """Supervised Intent Classifier with TF-IDF and calibrated probability estimation."""

    def __init__(self, model_type: str = "baseline_svm", model_path: Optional[str] = None):
        self.model_type = model_type
        self.model_path = model_path
        self.pipeline: Optional[Pipeline] = None
        self.is_trained = False

        if model_path and os.path.exists(model_path):
            self.load(model_path)
        else:
            self._init_pipeline()

    def _init_pipeline(self):
        # Character & word n-grams to handle typos and compound Vietnamese words
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),
            min_df=1,
            sublinear_tf=True,
        )
        if self.model_type == "baseline_logreg":
            clf = LogisticRegression(C=2.0, max_iter=400, solver="lbfgs")
        else:
            # Linear SVM using modified Huber loss to produce calibrated posterior probabilities
            clf = SGDClassifier(loss="modified_huber", penalty="l2", alpha=1e-4, max_iter=500, random_state=42)

        self.pipeline = Pipeline([
            ("tfidf", vectorizer),
            ("clf", clf),
        ])

    def fit(self, texts: List[str], labels: List[str]) -> None:
        normalized_texts = [VietnameseTextPreprocessor.preprocess(t).normalized_text for t in texts]
        self.pipeline.fit(normalized_texts, labels)
        self.is_trained = True

    def predict(self, raw_text: str) -> str:
        if not self.is_trained:
            return self._heuristic_fallback(raw_text)

        prep = VietnameseTextPreprocessor.preprocess(raw_text)
        pred = self.pipeline.predict([prep.normalized_text])[0]
        return pred

    def predict_proba(self, raw_text: str) -> Dict[str, float]:
        if not self.is_trained:
            fallback = self._heuristic_fallback(raw_text)
            return {i: (1.0 if i == fallback else 0.0) for i in ALL_INTENTS}

        prep = VietnameseTextPreprocessor.preprocess(raw_text)
        clf = self.pipeline.named_steps["clf"]
        tfidf = self.pipeline.named_steps["tfidf"]
        X_vec = tfidf.transform([prep.normalized_text])

        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X_vec)[0]
            classes = clf.classes_
            return {cls_name: float(p) for cls_name, p in zip(classes, probs)}
        else:
            pred = clf.predict(X_vec)[0]
            return {pred: 1.0}

    def _heuristic_fallback(self, raw_text: str) -> str:
        text = VietnameseTextPreprocessor.preprocess(raw_text).normalized_text
        if any(w in text for w in ("chào", "hello", "hi", "alo")):
            return "GREETING"
        if any(w in text for w in ("tạm biệt", "bye", "hẹn gặp lại")):
            return "GOODBYE"
        if any(w in text for w in ("chốt đơn", "xác nhận đơn", "đặt hàng", "mua hàng")):
            return "CREATE_ORDER"
        if any(w in text for w in ("thêm vào giỏ", "lấy cho tôi", "cho tôi 2", "cho tôi 1", "cho 1", "cho 2", "đặt 1", "đặt 2")):
            return "ADD_TO_CART"
        if any(w in text for w in ("bỏ", "xóa khỏi giỏ", "bớt")):
            return "REMOVE_FROM_CART"
        if any(w in text for w in ("giỏ hàng", "xem giỏ")):
            return "VIEW_CART"
        if any(w in text for w in ("bao nhiêu tiền", "giá bao nhiêu", "giá thế nào")):
            return "ASK_PRICE"
        if any(w in text for w in ("nguyên liệu", "làm từ gì", "thành phần")):
            return "ASK_INGREDIENTS"
        if any(w in text for w in ("dị ứng", "mẫn cảm")):
            return "ASK_ALLERGENS"
        if any(w in text for w in ("có cay không", "độ cay", "cay không")):
            return "ASK_SPICY_LEVEL"
        if any(w in text for w in ("còn món không", "hết món chưa", "còn không")):
            return "ASK_AVAILABILITY"
        if any(w in text for w in ("combo", "cho 2 người", "cho 3 người", "cho 4 người", "mâm cơm")):
            return "RECOMMEND_COMBO"
        if any(w in text for w in ("gợi ý", "tư vấn", "nên ăn gì")):
            return "RECOMMEND_FOOD"
        if any(w in text for w in ("giờ mở cửa", "địa chỉ", "quán ở đâu", "nhà hàng ở đâu", "phí ship")):
            return "ASK_RESTAURANT_INFO"
        if any(w in text for w in ("tìm", "có món", "món nước", "món khô", "món chay", "dưới", "khoảng")):
            return "FIND_FOOD"
        return "UNKNOWN"

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "is_trained": self.is_trained, "model_type": self.model_type}, filepath)

    def load(self, filepath: str) -> None:
        data = joblib.load(filepath)
        self.pipeline = data["pipeline"]
        self.is_trained = data["is_trained"]
        self.model_type = data.get("model_type", "baseline_svm")


class MultiIntentClassifier:
    """Detects primary and secondary intents in complex multi-sentence or compound utterances."""

    def __init__(self, single_classifier: IntentClassifier, threshold: float = 0.22):
        self.classifier = single_classifier
        self.threshold = threshold

    def detect_intents(self, raw_text: str) -> List[Tuple[str, float]]:
        probs = self.classifier.predict_proba(raw_text)
        sorted_intents = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        
        # Take primary intent
        primary = sorted_intents[0]
        results = [primary]

        # Multi-intent extraction: if secondary intent has probability >= threshold
        for intent, prob in sorted_intents[1:]:
            if prob >= self.threshold and intent != "UNKNOWN" and intent != primary[0]:
                results.append((intent, prob))

        return results

