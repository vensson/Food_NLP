"""Vietnamese Text Preprocessing Pipeline for SmartFood AI (Section 7.1).

Handles:
1. Unicode NFC normalization.
2. Whitespace and punctuation cleanup.
3. Case folding while preserving original tokens for display.
4. Currency normalization: '50k', '50 nghìn', '50 ngàn', '50.000đ', '50,000 vnd' -> '50000 đồng' (and formatted '50.000 đồng').
5. Slang, abbreviation, and common spelling error correction.
6. Contextual n-gram diacritic restoration for unaccented Vietnamese food queries
   (e.g. 'co mon nuoc nao duoi 50k ko cay' -> 'Có món nước nào dưới 50.000 đồng không cay?').
"""
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class PreprocessedText:
    original_text: str
    unicode_normalized: str
    normalized_text: str          # Lowercase, currency normalized to digits (e.g. "50000 đồng") for ML/NLP models
    restored_human_text: str      # Natural Vietnamese sentence with restored accents & formatted money
    tokens: List[str] = field(default_factory=list)
    extracted_money_values: List[int] = field(default_factory=list)
    was_unaccented: bool = False


class VietnameseTextPreprocessor:
    """Comprehensive Vietnamese text normalizer for the culinary domain."""

    # Multi-word phrase & bigram contextual mapping for accent restoration & spelling normalization
    PHRASE_RESTORATION_MAP: List[Tuple[str, str]] = [
        # Greeting & conversational phrases
        ("xin chao", "xin chào"),
        ("chao ban", "chào bạn"),
        ("chao shop", "chào shop"),
        ("chao quan", "chào quán"),
        ("tam biet", "tạm biệt"),
        ("hen gap lai", "hẹn gặp lại"),
        ("cam on", "cảm ơn"),
        # Question patterns
        ("co mon nuoc nao", "có món nước nào"),
        ("co mon kho nao", "có món khô nào"),
        ("co mon chay nao", "có món chay nào"),
        ("co mon man nao", "có món mặn nào"),
        ("co mon nao", "có món nào"),
        ("tim cho toi", "tìm cho tôi"),
        ("tim giup toi", "tìm giúp tôi"),
        ("tim mon", "tìm món"),
        ("goi y cho toi", "gợi ý cho tôi"),
        ("goi y mon", "gợi ý món"),
        ("tu van cho toi", "tư vấn cho tôi"),
        ("tu van mon", "tư vấn món"),
        ("muon an", "muốn ăn"),
        ("muon pho", "muốn phở"),
        ("muon bun", "muốn bún"),
        ("muon com", "muốn cơm"),
        ("muon uong", "muốn uống"),
        ("trua nay an gi", "trưa nay ăn gì"),
        ("sang nay an gi", "sáng nay ăn gì"),
        ("toi nay an gi", "tối nay ăn gì"),
        ("hom nay an gi", "hôm nay ăn gì"),
        ("doi qua", "đói quá"),
        ("co gi", "có gì"),
        ("an gi", "ăn gì"),
        ("uong gi", "uống gì"),
        ("dung cay", "đừng cay"),
        ("may tien", "mấy tiền"),
        ("nuoc uong", "nước uống"),
        ("do uong", "đồ uống"),
        ("thuc uong", "thức uống"),
        ("toi muon", "tôi muốn"),
        ("minh muon", "mình muốn"),
        ("cho toi hoi", "cho tôi hỏi"),
        ("cho minh hoi", "cho mình hỏi"),
        ("cho toi", "cho tôi"),
        ("cho minh", "cho mình"),
        ("lay cho toi", "lấy cho tôi"),
        ("dat mon", "đặt món"),
        ("chot don", "chốt đơn"),
        ("xac nhan don", "xác nhận đơn"),
        ("thanh toan", "thanh toán"),
        ("gio hang", "giỏ hàng"),
        ("xem gio hang", "xem giỏ hàng"),
        ("them vao gio", "thêm vào giỏ"),
        ("bo khoi gio", "bỏ khỏi giỏ"),
        ("xoa khoi gio", "xóa khỏi giỏ"),
        ("kiem tra don", "kiểm tra đơn"),
        ("theo doi don", "theo dõi đơn"),
        ("don hang", "đơn hàng"),
        ("thuc don", "thực đơn"),
        ("danh muc", "danh mục"),
        ("nha hang", "nhà hàng"),
        ("gio mo cua", "giờ mở cửa"),
        ("dia chi", "địa chỉ"),
        ("phi giao hang", "phí giao hàng"),
        ("phi ship", "phí ship"),
        # Food styles, diet & spicy levels
        ("mon nuoc", "món nước"),
        ("mon kho", "món khô"),
        ("mon tron", "món trộn"),
        ("mon chay", "món chay"),
        ("thuan chay", "thuần chay"),
        ("an chay", "ăn chay"),
        ("mon man", "món mặn"),
        ("khong cay", "không cay"),
        ("ko cay", "không cay"),
        ("k cay", "không cay"),
        ("it cay", "ít cay"),
        ("cay nhe", "cay nhẹ"),
        ("cay vua", "cay vừa"),
        ("cay nong", "cay nồng"),
        ("sieu cay", "siêu cay"),
        ("do cay", "độ cay"),
        ("bao nhieu tien", "bao nhiêu tiền"),
        ("gia bao nhieu", "giá bao nhiêu"),
        ("gia the nao", "giá thế nào"),
        ("con mon", "còn món"),
        ("con hang", "còn hàng"),
        ("het mon", "hết món"),
        ("het hang", "hết hàng"),
        ("nguyen lieu", "nguyên liệu"),
        ("thanh phan", "thành phần"),
        ("di ung", "dị ứng"),
        ("khau phan", "khẩu phần"),
        ("ngan sach", "ngân sách"),
        ("gioi han gia", "giới hạn giá"),
        ("bo gioi han gia", "bỏ giới hạn giá"),
        ("xoa dieu kien", "xóa điều kiện"),
        ("khong co", "không có"),
        ("khong chua", "không chứa"),
        ("tranh nguyen lieu", "tránh nguyên liệu"),
        # Popular Vietnamese dishes & ingredients without accents
        ("pho bo tai nam", "phở bò tái nạm"),
        ("pho bo vien", "phở bò viên"),
        ("pho bo", "phở bò"),
        ("pho ga", "phở gà"),
        ("pho chay", "phở chay"),
        ("bun bo hue", "bún bò huế"),
        ("bun rieu cua", "bún riêu cua"),
        ("bun rieu chay", "bún riêu chay"),
        ("bun rieu", "bún riêu"),
        ("bun cha", "bún chả"),
        ("bun thit nuong", "bún thịt nướng"),
        ("bun ca thu", "bún cá thu"),
        ("bun ca", "bún cá"),
        ("bun hai san", "bún hải sản"),
        ("bun moc", "bún mọc"),
        ("bun thang", "bún thang"),
        ("hu tieu nam vang", "hủ tiếu nam vang"),
        ("hu tieu", "hủ tiếu"),
        ("mien ga", "miến gà"),
        ("mien xao cua", "miến xào cua"),
        ("mien tron chay", "miến trộn chay"),
        ("com tam suon", "cơm tấm sườn"),
        ("com tam", "cơm tấm"),
        ("com ga xoi mo", "cơm gà xối mỡ"),
        ("com ga hoi an", "cơm gà hội an"),
        ("com ga xao sa ot", "cơm gà xào sả ớt"),
        ("com ga", "cơm gà"),
        ("com bo luc lac", "cơm bò lúc lắc"),
        ("com ca loc kho to", "cơm cá lóc kho tộ"),
        ("com chien hai san", "cơm chiên hải sản"),
        ("com chien chay", "cơm chiên chay"),
        ("com thit kho", "cơm thịt kho"),
        ("banh mi thit nuong", "bánh mì thịt nướng"),
        ("banh mi op la", "bánh mì ốp la"),
        ("banh mi chao", "bánh mì chảo"),
        ("banh mi chay", "bánh mì chay"),
        ("banh mi", "bánh mì"),
        ("goi cuon tom thit", "gỏi cuốn tôm thịt"),
        ("goi cuon chay", "gỏi cuốn chay"),
        ("goi cuon", "gỏi cuốn"),
        ("cha gio", "chả giò"),
        ("banh xeo", "bánh xèo"),
        ("canh ga chien", "cánh gà chiên"),
        ("lau thai hai san", "lẩu thái hải sản"),
        ("lau ga ham hat sen", "lẩu gà hầm hạt sen"),
        ("lau nam thuan chay", "lẩu nấm thuần chay"),
        ("lau bo nhung dam", "lẩu bò nhúng dấm"),
        ("mam com gia dinh", "mâm cơm gia đình"),
        ("che hat sen", "chè hạt sen"),
        ("che buoi", "chè bưởi"),
        ("banh flan", "bánh flan"),
        ("tra dao cam sa", "trà đào cam sả"),
        ("tra dao", "trà đào"),
        ("ca phe sua da", "cà phê sữa đá"),
        ("ca phe", "cà phê"),
        ("tra sen vang", "trà sen vàng"),
        ("nuoc dua tuoi", "nước dừa tươi"),
        # Ingredients & Allergens
        ("thit bo", "thịt bò"),
        ("thit ga", "thịt gà"),
        ("thit heo", "thịt heo"),
        ("hai san", "hải sản"),
        ("tom tuoi", "tôm tươi"),
        ("dau phong", "đậu phộng"),
        ("dau nanh", "đậu nành"),
        ("dau hu", "đậu hũ"),
        ("trung ga", "trứng gà"),
        ("sua dac", "sữa đặc"),
        ("nuoc mam", "nước mắm"),
        ("nuoc tuong", "nước tương"),
        ("hat sen", "hạt sen"),
        ("nam huong", "nấm hương"),
    ]

    # Single-word abbreviation & unaccented token fallback dictionary
    TOKEN_MAP: Dict[str, str] = {
        "ko": "không",
        "k": "không",
        "khong": "không",
        "hok": "không",
        "hong": "không",
        "chẳng": "không",
        "dc": "được",
        "đc": "được",
        "duoc": "được",
        "bn": "bao nhiêu",
        "bnhiu": "bao nhiêu",
        "nhiu": "nhiêu",
        "mik": "mình",
        "mk": "mình",
        "minh": "mình",
        "toi": "tôi",
        "tui": "tôi",
        "muon": "muốn",
        "pho": "phở",
        "bun": "bún",
        "uong": "uống",
        "gi": "gì",
        "re": "rẻ",
        "dat": "đắt",
        "ad": "admin",
        "shop": "nhà hàng",
        "quan": "quán",
        "mon": "món",
        "nuoc": "nước",
        "duoi": "dưới",
        "tren": "trên",
        "khoang": "khoảng",
        "tam": "tầm",
        "nguoi": "người",
        "ng": "người",
        "suat": "suất",
        "phan": "phần",
        "to": "tô",
        "dia": "đĩa",
        "ly": "ly",
        "coc": "cốc",
        " ổ ": " ổ ",
        "them": "thêm",
        "bo": "bỏ",
        "xoa": "xóa",
        "tim": "tìm",
        "hoi": "hỏi",
        "gia": "giá",
        "tien": "tiền",
        "ngon": "ngon",
        "nong": "nóng",
        "lanh": "lạnh",
        "mat": "mát",
        "ngot": "ngọt",
        "chua": "chua",
        "man": "mặn",
        "beo": "béo",
    }

    # Regex patterns for Vietnamese currency expressions
    # Examples: 50k, 50K, 50 nghìn, 50 ngàn, 50.000đ, 50,000 vnd, 150k, 200 cành
    CURRENCY_K_PATTERN = re.compile(
        r"\b(\d+(?:[.,]\d+)?)\s*(?:k|nghìn|ngàn|nghin|ngan|cành|canh)\b",
        re.IGNORECASE,
    )
    CURRENCY_DONG_PATTERN = re.compile(
        r"\b(\d{1,3}(?:[.,]\d{3})+|\d{4,7})\s*(?:đ|đồng|dong|vnd|vnđ)?\b",
        re.IGNORECASE,
    )

    @staticmethod
    def _has_vietnamese_diacritics(text: str) -> bool:
        for ch in text:
            if ord(ch) > 127:
                return True
        return False

    @classmethod
    def _format_vnd(cls, amount: int) -> str:
        return f"{amount:,}".replace(",", ".") + " đồng"

    @classmethod
    def normalize_currency(cls, text: str) -> Tuple[str, str, List[int]]:
        """Normalize currency expressions into machine form ('50000 đồng') and human form ('50.000 đồng')."""
        extracted_values: List[int] = []

        def replace_k(match: re.Match) -> str:
            raw_num = match.group(1).replace(",", ".")
            val = int(float(raw_num) * 1000)
            extracted_values.append(val)
            return f"{val} đồng"

        machine_text = cls.CURRENCY_K_PATTERN.sub(replace_k, text)

        def replace_dong(match: re.Match) -> str:
            raw_digits = re.sub(r"[.,]", "", match.group(1))
            if not raw_digits.isdigit():
                return match.group(0)
            val = int(raw_digits)
            if val < 1000:
                return match.group(0)
            if val not in extracted_values:
                extracted_values.append(val)
            return f"{val} đồng"

        machine_text = cls.CURRENCY_DONG_PATTERN.sub(replace_dong, machine_text)

        # Build human-friendly currency text (e.g. 50000 đồng -> 50.000 đồng)
        def humanize_dong(match: re.Match) -> str:
            val = int(match.group(1))
            return cls._format_vnd(val)

        human_text = re.sub(r"\b(\d{4,8})\s+đồng\b", humanize_dong, machine_text)
        return machine_text, human_text, extracted_values

    @classmethod
    def preprocess(cls, text: str) -> PreprocessedText:
        if not text or not text.strip():
            return PreprocessedText(
                original_text=text or "",
                unicode_normalized="",
                normalized_text="",
                restored_human_text="",
                tokens=[],
                extracted_money_values=[],
                was_unaccented=False,
            )

        # 1. Unicode NFC normalization & whitespace cleanup
        u_norm = unicodedata.normalize("NFC", text.strip())
        u_norm = re.sub(r"\s+", " ", u_norm)
        was_unaccented = not cls._has_vietnamese_diacritics(u_norm)

        # 2. Lowercase working copy & strip trailing punctuation for matching
        lowered = u_norm.lower()
        lowered = re.sub(r"[,:;!]+", " ", lowered)
        lowered = re.sub(r"\s+", " ", lowered).strip()

        # 3. Currency normalization first so '50k' becomes '50000 đồng'
        curr_machine, _, money_vals = cls.normalize_currency(lowered)

        # 4. Phrase-level contextual restoration
        working = f" {curr_machine} "
        # Handle initial 'co ' at the start of a question ("co mon..." -> "có món...")
        working = re.sub(r"^\s*co\s+", " có ", working)
        working = re.sub(r"\s+nao\s+", " nào ", working)

        for src_phrase, dst_phrase in cls.PHRASE_RESTORATION_MAP:
            pattern = re.compile(rf"(?<!\w){re.escape(src_phrase)}(?!\w)", re.IGNORECASE)
            working = pattern.sub(dst_phrase, working)

        # 5. Token-level normalization for remaining abbreviations / unaccented words
        raw_tokens = working.strip().split()
        norm_tokens: List[str] = []
        for i, tok in enumerate(raw_tokens):
            clean_tok = tok.strip("?.!")
            if clean_tok == "quan":
                if norm_tokens and norm_tokens[-1] in ("liên", "cơ", "bảo"):
                    norm_tokens.append("quan")
                    continue
            if clean_tok == "bot":
                next_tok = raw_tokens[i + 1].strip("?.!") if i + 1 < len(raw_tokens) else ""
                if (norm_tokens and norm_tokens[-1] in ("giảm", "xin")) or next_tok.isdigit():
                    norm_tokens.append("bớt")
                else:
                    norm_tokens.append("bot")
                continue
            if clean_tok in cls.TOKEN_MAP:
                mapped = cls.TOKEN_MAP[clean_tok]
                norm_tokens.extend(mapped.split())
            else:
                norm_tokens.append(clean_tok)

        normalized_text = " ".join(norm_tokens)
        normalized_text = re.sub(r"\s+", " ", normalized_text).strip()

        # 6. Construct human-readable restored sentence
        _, human_sentence, _ = cls.normalize_currency(normalized_text)
        if human_sentence:
            human_sentence = human_sentence[0].upper() + human_sentence[1:]
            if any(
                w in normalized_text
                for w in ("nào", "bao nhiêu", "không", "sao", "gì", "chưa", "hả", "nhỉ")
            ) and not human_sentence.endswith("?"):
                human_sentence += "?"

        return PreprocessedText(
            original_text=text,
            unicode_normalized=u_norm,
            normalized_text=normalized_text,
            restored_human_text=human_sentence,
            tokens=normalized_text.split(),
            extracted_money_values=money_vals,
            was_unaccented=was_unaccented,
        )

