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
                "lập trình",
                "python",
                "javascript",
                "java",
                "phương trình",
                "ai tạo ra",
                "quán bên cạnh",
                "nhà hàng bên cạnh",
                "quán đối diện",
                "quán khác",
                "có đông không",
                "đông khách không",
                "còn bàn không",
                "mấy bàn trống",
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
        if any(w in clean_no_dot for w in ("combo", "mâm cơm", "cặp đôi", "gia đình", "nhóm bạn", "liên hoan", "hai đứa")) or re.search(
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

        # 0.55 Allergen, cross-contamination safety & specific-dish ingredient questions (must check BEFORE FIND_FOOD / RECOMMEND_FOOD)
        if any(
            w in clean_no_dot
            for w in (
                "dùng chung dầu",
                "dầu chiên",
                "chế biến chung",
                "bếp chung",
                "dụng cụ chung",
                "lây nhiễm chéo",
                "nhiễm chéo",
            )
        ):
            return "ASK_ALLERGENS"

        # Dish-scoped allergen / ingredient check (supports both anaphora "món này/món đó" and explicit dish names)
        allergen_terms = (
            "dị ứng",
            "mẫn cảm",
            "ăn được không",
            "đậu phộng",
            "lạc",
            "tôm",
            "cua",
            "hải sản",
            "sữa",
            "gluten",
            "nước mắm",
            "mắm ruốc",
            "đậu nành",
            "trứng",
        )
        is_search_query = bool(
            re.search(r"\b(?:có\s+(?:món|đồ\s+uống|thức\s+uống|nước\s+uống)|(?:món|đồ\s+uống|thức\s+uống|nước\s+uống)\s+nào|tìm\s+(?:món|đồ\s+uống|thức\s+uống|nước\s+uống)|gợi\s+ý)\b", clean_no_dot)
            or re.search(r"\b(?:không\s+chứa|không\s+có)\b", clean_no_dot)
        )
        if re.search(r"\b(?:món này|món đó)\b", clean_no_dot):
            if any(w in clean_no_dot for w in allergen_terms) and any(
                w in clean_no_dot for w in ("có", "chứa", "dùng", "dị ứng", "ăn")
            ):
                return "ASK_ALLERGENS"
            if re.search(r"\b(?:món này|món đó)\s+có\s+(?:dùng\s+)?[a-zA-Z0-9_\s\u00C0-\u024F\u1EA0-\u1EF9]+", clean_no_dot):
                if not any(w in clean_no_dot for w in ("giá", "bao nhiêu", "còn không", "cay")):
                    return "ASK_INGREDIENTS"
        elif not is_search_query:
            # Explicit dish allergy suitability: "Tôi dị ứng tôm, ăn Bún hải sản chua cay được không?"
            if any(w in clean_no_dot for w in ("dị ứng", "mẫn cảm")) and re.search(
                r"\băn\b.*\bđược\s+(?:không|ko|k)\b", clean_no_dot
            ):
                return "ASK_ALLERGENS"
            # Explicit dish allergen check: "Phở bò tái nạm có sữa không?", "Bún bò Huế có dùng nước mắm không?"
            if re.search(
                r"\bcó\s+(?:chứa|dùng|bỏ|cho)?\s*(?:đậu phộng|lạc|tôm|cua|hải sản|sữa|gluten|nước mắm|mắm ruốc|đậu nành|trứng)\s+(?:không|ko|k)\b",
                clean_no_dot,
            ):
                return "ASK_ALLERGENS"

        # 0.6 Best-sellers / Popular / Casual Mealtime Craving & Consultation Discovery
        if any(
            w in clean_no_dot
            for w in (
                "bán chạy",
                "hot nhất",
                "ngon nhất",
                "phổ biến",
                "gợi ý món",
                "tư vấn món",
                "gợi ý giúp",
                "tư vấn giúp",
                "tư vấn cho",
                "chưa biết ăn gì",
                "không biết ăn gì",
                "ăn gì giờ",
                "nên ăn gì",
                "trưa nay ăn gì",
                "tối nay ăn gì",
                "sáng nay ăn gì",
                "chiều nay ăn gì",
                "hôm nay ăn gì",
                "giờ ăn gì",
                "ăn gì bây giờ",
                "đói quá",
                "đói bụng",
                "ăn gì cho đỡ ngán",
                "đỡ ngán",
                "nhẹ bụng",
                "ăn nhẹ",
                "ăn vặt",
                "lót dạ",
                "ăn no",
                "chắc bụng",
                "trời lạnh",
                "ấm bụng",
                "có gì mát",
                "mát mát",
                "giải nhiệt",
                "món khác",
                "đổi món",
                "quán có gì ngon",
                "có gì ngon",
                "món gì ngon",
                "đặc biệt của quán",
                "đặc sản",
            )
        ):
            return "RECOMMEND_FOOD"

        # 0.62 Ordinal cart addition referencing suggested items (e.g. "thêm món đầu", "lấy món số 1")
        if re.search(r"\b(?:thêm|lấy|chọn|đặt|gọi)\s+(?:cho\s+(?:tôi|mình)\s+)?(?:món\s+)?(?:đầu\s+tiên|đầu|số\s*[1-4]|thứ\s*[1-4])\b", clean_no_dot):
            return "ADD_TO_CART"

        # 0.65 Casual Add-to-Cart & Attribute guardrails before loose dish-name FIND_FOOD matching
        has_food_kw = bool(
            re.search(
                r"\b(?:phở|bún|cơm|miến|hủ tiếu|mì|bánh mì|bánh xèo|gỏi|chả giò|cánh gà|đậu hũ|lẩu|chè|bánh flan|trà|cà phê|nước dừa|nước uống|đồ uống|thức uống|tráng miệng|món chay|đồ chay|món mặn|món nước|món khô|món trộn)\b",
                clean_no_dot,
            )
        )
        if has_food_kw:
            if any(w in clean_no_dot for w in ("thêm vào giỏ", "vào giỏ", "bỏ vào giỏ")) or (
                re.search(r"\b(?:lấy|đặt|gọi|mua|order|cho)\s+(?:tôi\s+|mình\s+)?\d+\b", clean_no_dot)
                and not any(w in clean_no_dot for w in ("tìm", "gợi ý", "tư vấn", "dưới", "trên", "tầm", "khoảng"))
            ):
                return "ADD_TO_CART"
            if any(w in clean_no_dot for w in ("giới thiệu", "mô tả", "chi tiết món", "review", "là món như thế nào", "như thế nào")) and "nấu như thế nào" not in clean_no_dot:
                return "ASK_DESCRIPTION"
            if any(w in clean_no_dot for w in ("bao nhiêu tiền", "mấy tiền", "nhiêu tiền", "giá bao nhiêu", "giá thế nào", "giá sao", "bao nhiêu 1", "bao nhiêu một")) and not any(
                w in clean_no_dot for w in ("dưới", "trên", "tầm", "khoảng", "rẻ nhất", "đắt nhất")
            ):
                return "ASK_PRICE"
            if any(w in clean_no_dot for w in ("còn không", "con khong", "còn món không", "còn hàng", "hết chưa", "hết món", "còn bán không")):
                return "ASK_AVAILABILITY"
            if any(w in clean_no_dot for w in ("nguyên liệu", "thành phần", "làm từ gì", "nấu từ gì", "nấu như thế nào", "gồm những gì", "có những gì", "gồm gì")):
                return "ASK_INGREDIENTS"
            if any(w in clean_no_dot for w in ("có cay không", "cay lắm không", "độ cay", "cấp độ mấy", "cap do may")) or re.search(
                r"(?<!không\s)\bcay\s+không\b", clean_no_dot
            ):
                return "ASK_SPICY_LEVEL"

        # 0.7 Search by criteria / Price / Spice / Category / Ingredients:
        # Price constraint queries without combo (e.g. "món nào trên 70k đi", "hơn 70k mà?", "dưới 50k", "100k trở lên")
        if re.search(
            r"\b(?:trên|hơn|cao hơn|dưới|ít hơn|tầm|khoảng|từ|có)\s+\d+(?:[.,]\d+)?\s*(?:k|nghìn|ngàn|đ|đồng)?\b"
            r"|\b\d+(?:[.,]\d+)?\s*(?:k|nghìn|ngàn|đ|đồng)?\s+(?:trở lên|trở xuống|đổ lại|ăn gì|mua gì)\b",
            clean_no_dot,
        ):
            return "FIND_FOOD"

        # Spicy food searches (e.g. "món cay cấp độ 5", "tìm món cay", "đừng cay")
        # Exclude spice-level questions about a dish ("có cay không", "cay lắm không", "cấp độ mấy", "ăn được không")
        if re.search(r"\b(?:món\s+)?(?:cay|siêu cay|cay nồng|ít cay|không cay|đừng cay|cấp độ\s*\d+)\b", clean_no_dot):
            if not any(
                w in clean_no_dot
                for w in ("có cay không", "cay lắm không", "độ cay", "cay không", "cấp độ mấy", "cap do may", "ăn được không")
            ):
                return "FIND_FOOD"

        # Casual avoid / exclusion searches (e.g. "né thịt bò", "không ăn tôm")
        if re.search(r"\b(?:né|tránh|kiêng|không ăn|không lấy)\s+(?:món\s+|có\s+)?(?:thịt|bò|gà|heo|tôm|cua|cá|hải sản|đậu phộng|lạc|sữa|trứng|nước mắm)\b", clean_no_dot):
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
                "vừa rẻ",
                "nhiều topping",
                "món nào rẻ",
                "giá rẻ",
                "rẻ nhất",
                "giá thấp nhất",
                "thấp tiền nhất",
                "ít tiền nhất",
                "tiết kiệm nhất",
                "đắt nhất",
                "mắc nhất",
                "giá cao nhất",
                "cao tiền nhất",
            )
        ):
            return "FIND_FOOD"
        if re.search(r"\b(?:thông tin về\s+)?(?:các\s+loại|danh sách)\s+(?:trà|cà phê|nước|chè|bún|phở|cơm|bánh mì|lẩu|món)\b", clean_no_dot):
            return "FIND_FOOD"
        if re.search(r"\b(?:món\s+(?:nào\s+)?(?:liên quan\s+đến|nấu\s+từ|làm\s+từ|có|chứa)|có\s+món\s+.*nào)\b", clean_no_dot):
            return "FIND_FOOD"
        if (
            re.search(
                r"\b(?:muốn\s+ăn|muốn\s+uống|muốn|thèm|tìm|kiếm|cho\s+xem|xem|cho\s+tôi|cho\s+mình|có)\s+(?:món\s+|tô\s+|đĩa\s+|ly\s+|ổ\s+)?(?:phở|bún|cơm|miến|hủ tiếu|mì|bánh mì|bánh xèo|gỏi|chả giò|cánh gà|đậu hũ|lẩu|chè|bánh flan|trà|cà phê|nước dừa|nước|đồ uống|thức uống|tráng miệng)\b"
                r"|^\s*(?:ăn|uống)?\s*(?:món\s+|tô\s+|đĩa\s+|ly\s+|ổ\s+)?(?:phở|bún|cơm|miến|hủ tiếu|mì|bánh mì|bánh xèo|gỏi|lẩu|chè|bánh flan|trà|cà phê|nước dừa|nước uống|đồ uống|thức uống|tráng miệng|món chay|đồ chay|món nước|món khô|món trộn)(?:\s+(?:bò|gà|heo|cá|chay|huế|tấm|riêu|mọc|đào|sen|sữa đá))?\s*$",
                clean_no_dot,
            )
            and not any(
                w in clean_no_dot
                for w in (
                    "giá",
                    "bao nhiêu",
                    "mấy tiền",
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

        # Guard against misclassifying single-dish/casual utterances (e.g. "muốn phở") as group COMBO
        if pred == "RECOMMEND_COMBO" and not (
            any(w in clean_no_dot for w in ("combo", "mâm cơm", "gia đình", "nhóm", "tiệc", "tụ tập", "ăn chung", "set ăn"))
            or re.search(r"\b\d+\s*người\b", clean_no_dot)
        ):
            pred = "FIND_FOOD"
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

