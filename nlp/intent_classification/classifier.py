"""Intent Classifier supporting Baseline (TF-IDF + SVM / Logistic Regression) & Multi-intent detection (Section 7.2)."""
import os
import re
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
        t = prep.normalized_text

        # 0. Immediate guardrail for GIF / Media / Out-of-domain queries
        if any(w in t for w in ("[gif]", "gif", "gửi ảnh", "cho xem ảnh", "meme", "sticker")):
            return "UNKNOWN"

        clean_no_dot = re.sub(r"[^\w\s]", " ", t)
        clean_no_dot = re.sub(r"\s+", " ", clean_no_dot).strip()

        # 0.0 Restaurant Info & Policy queries (check before OOD 'mấy giờ' and before CREATE_ORDER 'thanh toán')
        if any(
            w in clean_no_dot
            for w in (
                "giờ mở cửa",
                "mở cửa",
                "đóng cửa",
                "địa chỉ quán",
                "địa chỉ nhà hàng",
                "quán ở đâu",
                "nhà hàng ở đâu",
                "phí ship",
                "phí giao hàng",
                "phí vận chuyển",
                "chính sách giao hàng",
                "chính sách thanh toán",
                "phương thức thanh toán",
                "hình thức thanh toán",
                "số điện thoại quán",
                "hotline",
            )
        ):
            return "ASK_RESTAURANT_INFO"

        if any(
            w in t
            for w in (
                "thời tiết",
                "nhiệt độ",
                "thủ đô",
                "tổng thống",
                "chứng khoán",
                "giá vàng",
                "chuyện cười",
                "hát một bài",
                "code python",
                "phương trình",
                "ai tạo ra",
            )
        ) or ("mấy giờ" in t and not any(w in t for w in ("mở cửa", "đóng cửa", "giao hàng", "hoạt động"))):
            return "UNKNOWN"

        # 0.05 Filter-clearing / search reset utterances in multi-turn dialogue
        if any(
            w in clean_no_dot
            for w in (
                "bỏ giới hạn giá",
                "bỏ giá",
                "không giới hạn giá",
                "không giới hạn tiền",
                "bỏ ngân sách",
                "bỏ điều kiện",
                "bỏ ăn chay",
                "bỏ món chay",
                "xóa điều kiện",
                "xóa hết điều kiện",
                "xoá điều kiện",
                "xoá hết điều kiện",
            )
        ):
            return "FIND_FOOD"

        # 0.1 Cart view queries (check before ASK_FOOD_CATEGORY for "danh sách món đã chọn", and ignore "thêm ... vào giỏ")
        if any(w in clean_no_dot for w in ("danh sách món đã chọn", "xem lại danh sách món")) or (
            any(
                w in clean_no_dot
                for w in (
                    "kiểm tra giỏ",
                    "xem giỏ",
                    "giỏ hàng của tôi",
                    "giỏ hàng có gì",
                    "giỏ hàng tôi có gì",
                    "trong giỏ có gì",
                    "giỏ hàng đang có",
                    "giỏ hàng",
                    "coi giỏ",
                    "giỏ của tôi",
                )
            )
            and not any(w in clean_no_dot for w in ("thêm", "vào giỏ", "bỏ", "xóa", "xoá", "hủy", "huỷ"))
        ):
            return "VIEW_CART"

        # 0.2 Combo / Group dining (check before ASK_FOOD_CATEGORY so "Đi nhóm 2 người nên gọi những món gì" matches combo)
        if any(w in clean_no_dot for w in ("combo", "mâm cơm")) or re.search(
            r"\b(?:cho|đi|nhóm|hợp\s+với|dành\s+cho|với)\s+\d+\s+người\b", clean_no_dot
        ):
            return "RECOMMEND_COMBO"

        # 0.3 Menu & Food list queries
        if re.search(r"^\s*(?:tôi\s+)?(?:muốn|cần)?\s*(?:order|đặt món|gọi món|mua món)\s*$", clean_no_dot) \
           or any(w in clean_no_dot for w in ("thực đơn", "menu", "những món gì", "danh sách món", "toàn bộ món", "các món nào", "danh mục")) \
           or re.search(r"\b(?:quán|nhà hàng|tiệm|ở đây)\s+(?:có|bán)\s+(?:cái\s+gì|gì|những\s+gì|những\s+món\s+gì|món\s+gì)\b", clean_no_dot) \
           or re.search(r"\b(?:có|bán)\s+(?:những\s+món\s+gì|món\s+gì|cái\s+gì)\b", clean_no_dot):
            return "ASK_FOOD_CATEGORY"

        # 0.4 Cart item removal: "tôi muốn huỷ món gỏi cuốn", "bỏ 1 phở bò", "xóa món trà đào"
        if (
            re.search(r"\b(hủy|huỷ|bỏ|xóa|xoá|bớt|trừ)\s+(?:món\s+|phần\s+|tô\s+|suất\s+|đĩa\s+|ly\s+)?([a-zA-Z0-9_\s\u00C0-\u024F\u1EA0-\u1EF9]+)", t)
            and not any(
                w in t
                for w in (
                    "hủy đơn",
                    "hủy đặt món",
                    "hủy tất cả",
                    "hủy yêu cầu",
                    "thôi hủy đi",
                    "giới hạn",
                    "điều kiện",
                    "ngân sách",
                    "tìm món",
                    "có món",
                    "không bỏ",
                )
            )
        ):
            return "REMOVE_FROM_CART"

        # 0.5 Checkout / Order completion
        if any(w in t for w in ("chốt đơn", "xác nhận đặt hàng", "xác nhận đơn", "tiến hành đặt")) or (
            "thanh toán" in t and not any(w in t for w in ("chính sách", "phương thức", "hình thức"))
        ):
            return "CREATE_ORDER"

        # 0.6 Best-sellers / Popular / Recommendations
        if any(
            w in clean_no_dot
            for w in (
                "bán chạy",
                "hot nhất",
                "ngon nhất",
                "phổ biến",
                "gợi ý món",
                "tư vấn món",
                "gợi ý giúp mình",
                "tư vấn giúp mình",
                "nên ăn gì",
                "quán có gì ngon",
                "đặc biệt của quán",
            )
        ):
            return "RECOMMEND_FOOD"

        # 0.7 Search by criteria / Price / Spice / Category / Ingredients:
        # Price constraint queries without combo (e.g. "món nào trên 70k đi", "hơn 70k mà?", "dưới 50k", "tầm 40k")
        if re.search(r"\b(?:trên|hơn|cao hơn|dưới|ít hơn|tầm|khoảng|từ)\s+\d+(?:[.,]\d+)?\s*(?:k|nghìn|ngàn|đ|đồng)?\b", clean_no_dot):
            return "FIND_FOOD"

        # Spicy food searches (e.g. "món cay cấp độ 5", "tìm món cay", "món siêu cay")
        # Exclude spice-level questions about a dish ("có cay không", "cay lắm không", "cấp độ mấy", "ăn được không")
        if re.search(r"\b(?:món\s+)?(?:cay|siêu cay|cay nồng|ít cay|không cay|cấp độ\s*\d+)\b", clean_no_dot):
            if not any(
                w in clean_no_dot
                for w in ("có cay không", "cay lắm không", "độ cay", "cay không", "cấp độ mấy", "cap do may", "ăn được không")
            ):
                return "FIND_FOOD"

        if any(
            w in clean_no_dot
            for w in (
                "order món nước",
                "order nước uống",
                "đặt món nước",
                "món nước",
                "món khô",
                "món chay",
                "món mặn",
                "nước uống",
                "đồ uống",
                "thức uống",
                "nước giải khát",
                "uống nước",
                "tìm nước",
                "giảm giá",
                "khuyến mãi",
                "ưu đãi",
                "tìm món",
                "kiếm món",
            )
        ):
            return "FIND_FOOD"
        if re.search(r"\b(?:thông tin về\s+)?(?:các\s+loại|danh sách)\s+(?:trà|cà phê|nước|chè|bún|phở|cơm|bánh mì|lẩu|món)\b", clean_no_dot):
            return "FIND_FOOD"
        if re.search(r"\b(?:món\s+(?:nào\s+)?(?:liên quan\s+đến|nấu\s+từ|làm\s+từ|có|chứa)|có\s+món\s+.*nào)\b", clean_no_dot):
            return "FIND_FOOD"
        if (
            re.search(
                r"\b(?:muốn ăn|thèm|tìm|cho xem|xem|có)\s+(?:món\s+)?(?:phở|bún|cơm|miến|hủ tiếu|mì|bánh mì|gỏi|lẩu|chè|trà|cà phê|nước|đồ uống|tráng miệng)\b",
                clean_no_dot,
            )
            and not any(
                w in clean_no_dot
                for w in (
                    "giá",
                    "bao nhiêu",
                    "còn không",
                    "hết chưa",
                    "nguyên liệu",
                    "thành phần",
                    "dị ứng",
                    "có cay",
                    "độ cay",
                    "thêm",
                    "vào giỏ",
                    "bỏ",
                    "xóa",
                    "xoá",
                    "hủy",
                    "huỷ",
                )
            )
        ):
            return "FIND_FOOD"

        clf = self.pipeline.named_steps["clf"]
        tfidf = self.pipeline.named_steps["tfidf"]
        X_vec = tfidf.transform([t])
        pred = clf.predict(X_vec)[0]

        # Calibrated confidence threshold check (Lab 09 standard)
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X_vec)[0]
            if float(probs.max()) < 0.22:
                return "UNKNOWN"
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

