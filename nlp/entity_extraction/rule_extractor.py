"""Rule-based & Gazetteer Slot/Entity Extractor for Vietnamese Culinary Queries (Section 7.3)."""
import re
from typing import Any, Dict, List, Optional, Tuple
from nlp.preprocessing.normalizer import VietnameseTextPreprocessor


class RuleBasedEntityExtractor:
    """Extracts structured culinary slots using regex patterns, gazetteers, and negation scope rules."""

    VIETNAMESE_NUMBER_WORDS: Dict[str, int] = {
        "một": 1,
        "hai": 2,
        "ba": 3,
        "bốn": 4,
        "năm": 5,
        "sáu": 6,
        "bảy": 7,
        "tám": 8,
        "chín": 9,
        "mười": 10,
    }

    FOOD_STYLE_PATTERNS: List[Tuple[str, str]] = [
        (r"\b(món nước|có nước|nước dùng|nước lèo|súp|canh|lẩu)\b", "SOUP"),
        (r"\b(món khô|đồ khô|khô)\b", "DRY"),
        (r"\b(món trộn|bún trộn|phở trộn|miến trộn|trộn)\b", "MIXED"),
    ]

    DIET_PATTERNS: List[Tuple[str, str]] = [
        (r"\b(thuần chay|vegan)\b", "VEGAN"),
        (r"\b(món chay|ăn chay|đồ chay|chay)\b", "VEGETARIAN"),
        (r"\b(món mặn|ăn mặn|đồ mặn)\b", "NON_VEGETARIAN"),
    ]

    SPICY_PATTERNS: List[Tuple[str, str]] = [
        (r"\b(không cay|ko cay|k cay|chẳng cay|không ăn cay|dị ứng cay|cấp độ\s*0|cấp\s*0)\b", "NONE"),
        (r"\b(ít cay|cay nhẹ|hơi cay|the nhẹ|cấp độ\s*[1-2]|cấp\s*[1-2]|level\s*[1-2])\b", "MILD"),
        (r"\b(cay nồng|siêu cay|rất cay|thật cay|cực cay|cấp độ\s*[4-7]|cấp\s*[4-7]|level\s*[4-7])\b", "HOT"),
        (r"\b(cay vừa|vừa cay|ăn cay|món cay|có vị cay|cấp độ\s*3|cấp\s*3|level\s*3|cay)\b", "MEDIUM"),
    ]

    FLAVOR_PATTERNS: List[Tuple[str, str]] = [
        (r"\b(chua ngọt)\b", "SOUR"),
        (r"\b(chua thanh|chua cay|vị chua|chua)\b", "SOUR"),
        (r"\b(ngọt thanh|ngọt dịu|hảo ngọt|vị ngọt|ngọt)\b", "SWEET"),
        (r"\b(béo ngậy|vị béo|béo)\b", "RICH"),
        (r"\b(đậm đà|mặn mà|vị mặn)\b", "SALTY"),
        (r"\b(thơm ngon|dậy vị|thanh đạm)\b", "SAVORY"),
    ]

    ALLERGEN_PATTERNS: List[Tuple[str, str]] = [
        (r"\b(đậu phộng|lạc|bơ đậu phộng)\b", "PEANUT"),
        (r"\b(tôm|cua|ghẹ|giáp xác|mắm ruốc)\b", "SHELLFISH"),
        (r"\b(hải sản|cá|mực|nghêu|ngao|nước mắm)\b", "SEAFOOD"),
        (r"\b(gluten|lúa mì|bột mì)\b", "GLUTEN"),
        (r"\b(đậu nành|đậu hũ|tàu hũ|xì dầu|nước tương)\b", "SOY"),
        (r"\b(trứng gà|trứng vịt|trứng)\b", "EGG"),
        (r"\b(sữa bò|sữa đặc|phô mai|bơ sữa|lactose|sữa)\b", "DAIRY"),
        (r"\b(hạt mè|mè rang|vừng|dầu mè)\b", "SESAME"),
    ]

    INGREDIENT_GAZETTEER: List[Tuple[str, str]] = [
        ("thịt bò", "thịt bò"),
        ("gầu bò", "gầu bò"),
        ("bò viên", "bò viên"),
        ("thịt gà", "thịt gà"),
        ("thịt heo", "thịt heo"),
        ("sườn heo", "sườn heo"),
        ("giò heo", "giò heo"),
        ("chả lụa", "chả lụa"),
        ("chả giò", "chả giò"),
        ("tôm tươi", "tôm tươi"),
        ("tôm", "tôm tươi"),
        ("mực tươi", "mực tươi"),
        ("mực", "mực tươi"),
        ("cua đồng", "cua đồng"),
        ("cá lóc", "cá lóc"),
        ("chả cá", "chả cá thu"),
        ("nghêu", "nghêu"),
        ("trứng gà", "trứng gà"),
        ("trứng", "trứng gà"),
        ("đậu hũ non", "đậu hũ non"),
        ("đậu hũ", "đậu hũ"),
        ("tàu hũ ky", "tàu hũ ky"),
        ("nấm hương", "nấm hương"),
        ("nấm đùi gà", "nấm đùi gà"),
        ("nấm rơm", "nấm rơm"),
        ("nấm", "nấm hương"),
        ("đậu phộng", "đậu phộng rang"),
        ("lạc", "đậu phộng rang"),
        ("mè rang", "mè rang"),
        ("nước mắm", "nước mắm"),
        ("mắm ruốc", "mắm ruốc huế"),
        ("nước tương", "nước tương"),
        ("xì dầu", "nước tương"),
        ("hạt sen", "hạt sen"),
        ("nước cốt dừa", "nước cốt dừa"),
        ("sữa đặc", "sữa đặc"),
        ("hành lá", "hành lá & ngò rí"),
        ("hành", "hành lá & ngò rí"),
        ("sả", "sả tươi"),
        ("ớt", "ớt tươi"),
        ("bò", "thịt bò"),
        ("gà", "thịt gà"),
        ("heo", "thịt heo"),
        ("cá", "cá lóc"),
    ]

    # Default food name aliases (ordered longest-first to avoid partial matches)
    DEFAULT_FOOD_GAZETTEER: List[Tuple[str, str]] = [
        ("phở bò tái nạm truyền thống", "Phở Bò Tái Nạm Truyền Thống"),
        ("phở bò tái nạm", "Phở Bò Tái Nạm Truyền Thống"),
        ("phở bò viên đặc biệt", "Phở Bò Viên Đặc Biệt"),
        ("phở bò viên", "Phở Bò Viên Đặc Biệt"),
        ("phở bò", "Phở Bò Tái Nạm Truyền Thống"),
        ("phở gà ta lá chanh", "Phở Gà Ta Lá Chanh"),
        ("phở gà trộn xì dầu", "Phở Gà Trộn Xì Dầu Hành Phi"),
        ("phở gà trộn", "Phở Gà Trộn Xì Dầu Hành Phi"),
        ("phở gà", "Phở Gà Ta Lá Chanh"),
        ("phở chay nấm hương", "Phở Chay Nấm Hương Rau Củ"),
        ("phở chay", "Phở Chay Nấm Hương Rau Củ"),
        ("bún bò huế đặc biệt siêu cay", "Bún Bò Huế Đặc Biệt Siêu Cay"),
        ("bún bò huế siêu cay", "Bún Bò Huế Đặc Biệt Siêu Cay"),
        ("bún bò huế giò heo", "Bún Bò Huế Giò Heo"),
        ("bún bò huế", "Bún Bò Huế Giò Heo"),
        ("bún bò nam bộ", "Bún Bò Nam Bộ Trộn Đậu Phộng"),
        ("bún riêu cua đồng", "Bún Riêu Cua Đồng Đậu Hũ"),
        ("bún riêu chay", "Bún Riêu Chay Đậu Hũ Non"),
        ("bún riêu", "Bún Riêu Cua Đồng Đậu Hũ"),
        ("bún huế chay", "Bún Huế Chay Nấm Đậu Hũ"),
        ("hủ tiếu nam vang", "Hủ Tiếu Nam Vang Nước"),
        ("hủ tiếu", "Hủ Tiếu Nam Vang Nước"),
        ("miến gà măng nấm", "Miến Gà Măng Nấm Hương"),
        ("miến gà", "Miến Gà Măng Nấm Hương"),
        ("bún cá thu nha trang", "Bún Cá Thu Nha Trang"),
        ("bún cá thu", "Bún Cá Thu Nha Trang"),
        ("bún cá", "Bún Cá Thu Nha Trang"),
        ("bún hải sản chua cay", "Bún Hải Sản Chua Cay Thái Việt"),
        ("bún hải sản", "Bún Hải Sản Chua Cay Thái Việt"),
        ("bún mọc sườn non", "Bún Mọc Sườn Non Hà Nội"),
        ("bún mọc", "Bún Mọc Sườn Non Hà Nội"),
        ("bún thang phố cổ", "Bún Thang Phố Cổ (Tạm hết)"),
        ("bún thang", "Bún Thang Phố Cổ (Tạm hết)"),
        ("cơm tấm sườn bì chả", "Cơm Tấm Sườn Bì Chả Trứng"),
        ("cơm tấm sườn", "Cơm Tấm Sườn Bì Chả Trứng"),
        ("cơm tấm", "Cơm Tấm Sườn Bì Chả Trứng"),
        ("cơm gà xối mỡ", "Cơm Gà Xối Mỡ Giòn Rụm"),
        ("cơm gà hội an", "Cơm Gà Hội An Xé Phay"),
        ("cơm gà xào sả ớt", "Cơm Gà Xào Sả Ớt Cay Nồng"),
        ("cơm gà", "Cơm Gà Xối Mỡ Giòn Rụm"),
        ("cơm bò lúc lắc", "Cơm Bò Lúc Lắc Khoai Tây"),
        ("cơm cá lóc kho tộ", "Cơm Cá Lóc Kho Tộ Miền Tây"),
        ("cơm cá kho", "Cơm Cá Lóc Kho Tộ Miền Tây"),
        ("cơm chiên hải sản", "Cơm Chiên Hải Sản Hoàng Kim"),
        ("cơm chiên dương châu thuần chay", "Cơm Chiên Dương Châu Thuần Chay Hạt Sen"),
        ("cơm chiên chay", "Cơm Chiên Dương Châu Thuần Chay Hạt Sen"),
        ("cơm thịt kho tàu", "Cơm Thịt Kho Tàu Trứng Vịt Nước Dừa"),
        ("cơm thịt kho", "Cơm Thịt Kho Tàu Trứng Vịt Nước Dừa"),
        ("đậu hũ kho nấm", "Đậu Hũ Kho Nấm Đông Cô Cơm Trắng"),
        ("bún chả hà nội", "Bún Chả Hà Nội Truyền Thống"),
        ("bún chả", "Bún Chả Hà Nội Truyền Thống"),
        ("bún thịt nướng chả giò", "Bún Thịt Nướng Chả Giò Nam Bộ"),
        ("bún thịt nướng", "Bún Thịt Nướng Chả Giò Nam Bộ"),
        ("miến xào cua bể", "Miến Xào Cua Bể & Tôm Tươi"),
        ("miến xào cua", "Miến Xào Cua Bể & Tôm Tươi"),
        ("miến trộn chay", "Miến Trộn Chay Hàn Quốc Ngũ Sắc"),
        ("mì xào bò", "Mì Xào Bò Rau Cải Giòn"),
        ("bánh mì thịt nướng", "Bánh Mì Thịt Nướng Đặc Biệt"),
        ("bánh mì ốp la", "Bánh Mì Ốp La Hai Trứng Nước Tương"),
        ("bánh mì chảo bò trứng", "Bánh Mì Chảo Bò Trứng Đặc Biệt"),
        ("bánh mì chảo", "Bánh Mì Chảo Bò Trứng Đặc Biệt"),
        ("bánh mì chay", "Bánh Mì Chay Bì Tàu Hũ Ky"),
        ("bánh mì", "Bánh Mì Thịt Nướng Đặc Biệt"),
        ("gỏi cuốn chay", "Gỏi Cuốn Chay Đậu Hũ Bơ Đậu Phộng"),
        ("gỏi cuốn tôm thịt", "Gỏi Cuốn Tôm Thịt Truyền Thống"),
        ("gỏi cuốn", "Gỏi Cuốn Tôm Thịt Truyền Thống"),
        ("chả giò rế hải sản", "Chả Giò Rế Hải Sản Giòn Rụm"),
        ("chả giò", "Chả Giò Rế Hải Sản Giòn Rụm"),
        ("gỏi ngó sen tôm thịt", "Gỏi Ngó Sen Tôm Thịt Chua Ngọt"),
        ("gỏi ngó sen", "Gỏi Ngó Sen Tôm Thịt Chua Ngọt"),
        ("bánh xèo tôm thịt", "Bánh Xèo Tôm Thịt Miền Tây"),
        ("bánh xèo", "Bánh Xèo Tôm Thịt Miền Tây"),
        ("cánh gà chiên nước mắm", "Cánh Gà Chiên Nước Mắm Tỏi Ớt"),
        ("cánh gà chiên", "Cánh Gà Chiên Nước Mắm Tỏi Ớt"),
        ("đậu hũ non sốt tứ xuyên", "Đậu Hũ Non Sốt Tứ Xuyên Chay Cay Nồng"),
        ("canh nấm hạt sen chay", "Canh Nấm Hạt Sen Thanh Nhiệt Chay"),
        ("lẩu thái hải sản", "Lẩu Thái Hải Sản Chua Cay (2-3 Người)"),
        ("lẩu thái", "Lẩu Thái Hải Sản Chua Cay (2-3 Người)"),
        ("lẩu gà ta hầm hạt sen", "Lẩu Gà Ta Hầm Hạt Sen Nấm Hương (3-4 Người)"),
        ("lẩu gà", "Lẩu Gà Ta Hầm Hạt Sen Nấm Hương (3-4 Người)"),
        ("lẩu nấm thiên nhiên thuần chay", "Lẩu Nấm Thiên Nhiên Thuần Chay (2-3 Người)"),
        ("lẩu nấm chay", "Lẩu Nấm Thiên Nhiên Thuần Chay (2-3 Người)"),
        ("lẩu bò nhúng dấm", "Lẩu Bò Nhúng Dấm Nước Dừa (3-4 Người)"),
        ("lẩu bò", "Lẩu Bò Nhúng Dấm Nước Dừa (3-4 Người)"),
        ("mâm cơm gia đình", "Mâm Cơm Gia Đình Sum Vầy (3-4 Người)"),
        ("chè hạt sen long nhãn", "Chè Hạt Sen Long Nhãn Thanh Mát"),
        ("chè hạt sen", "Chè Hạt Sen Long Nhãn Thanh Mát"),
        ("chè bưởi cốt dừa", "Chè Bưởi Cốt Dừa Đậu Xanh"),
        ("chè bưởi", "Chè Bưởi Cốt Dừa Đậu Xanh"),
        ("bánh flan caramen", "Bánh Flan Caramen Sữa Tươi Trứng Gà"),
        ("bánh flan", "Bánh Flan Caramen Sữa Tươi Trứng Gà"),
        ("trà đào cam sả", "Trà Đào Cam Sả Mát Lạnh"),
        ("trà đào", "Trà Đào Cam Sả Mát Lạnh"),
        ("cà phê sữa đá", "Cà Phê Sữa Đá Phin Truyền Thống"),
        ("cà phê", "Cà Phê Sữa Đá Phin Truyền Thống"),
        ("trà sen vàng", "Trà Sen Vàng Kem Sữa"),
        ("trà sen", "Trà Sen Vàng Kem Sữa"),
        ("nước dừa tươi hạt sen", "Nước Dừa Tươi Hạt Sen Mát Lạnh"),
        ("nước dừa", "Nước Dừa Tươi Hạt Sen Mát Lạnh"),
    ]

    def __init__(self, custom_food_names: Optional[List[str]] = None) -> None:
        self.food_gazetteer = list(self.DEFAULT_FOOD_GAZETTEER)
        if custom_food_names:
            existing_lowers = {alias for alias, _ in self.food_gazetteer}
            for fname in custom_food_names:
                fl = fname.lower().strip()
                if fl not in existing_lowers:
                    self.food_gazetteer.append((fl, fname))
            self.food_gazetteer.sort(key=lambda x: len(x[0]), reverse=True)

    def _replace_number_words(self, text: str) -> str:
        out = text
        for word, digit in self.VIETNAMESE_NUMBER_WORDS.items():
            out = re.sub(rf"\b{word}\b", str(digit), out)
        return out

    def extract(self, raw_text: str) -> Dict[str, Any]:
        prep = VietnameseTextPreprocessor.preprocess(raw_text)
        text = self._replace_number_words(prep.normalized_text)
        entities: Dict[str, Any] = {}

        # 1. Extract Price Constraints (MIN_PRICE, MAX_PRICE)
        # Range: "từ 30000 đồng đến 60000 đồng"
        range_match = re.search(
            r"(?:từ|khoảng)\s*(\d{4,8})\s*(?:đồng)?\s*(?:đến|tới|-)\s*(\d{4,8})\s*(?:đồng)?",
            text,
        )
        if range_match:
            entities["min_price"] = int(range_match.group(1))
            entities["max_price"] = int(range_match.group(2))
        else:
            max_match = re.search(
                r"(?:dưới|tối đa|không quá|đổ lại|trở xuống|tầm|khoảng|có|ngân sách|với)\s*(\d{4,8})\s*đồng",
                text,
            )
            if max_match:
                entities["max_price"] = int(max_match.group(1))
            else:
                min_match = re.search(
                    r"(?:trên|hơn|lớn hơn|cao hơn|từ|ít nhất|tối thiểu|trở lên)\s*(\d{4,8})\s*đồng",
                    text,
                )
                if min_match:
                    entities["min_price"] = int(min_match.group(1))
                elif prep.extracted_money_values:
                    # Fallback check if price expression indicated greater-than
                    if any(w in text for w in ("trên", "hơn", "cao hơn", "lớn hơn", "từ", "trở lên")):
                        entities["min_price"] = prep.extracted_money_values[0]
                    else:
                        entities["max_price"] = prep.extracted_money_values[0]

        # 2. Extract PERSON_COUNT (e.g. "đi 3 người", "cho 4 người")
        person_match = re.search(r"\b(\d{1,2})\s*(?:người|khách|suất ăn nhóm|bạn)\b", text)
        if person_match:
            entities["person_count"] = int(person_match.group(1))

        # 3. Extract FOOD_STYLE
        for pattern, style_code in self.FOOD_STYLE_PATTERNS:
            if re.search(pattern, text):
                entities["food_style"] = style_code
                break

        # 4. Extract DIET_TYPE
        for pattern, diet_code in self.DIET_PATTERNS:
            if re.search(pattern, text):
                entities["diet_type"] = diet_code
                break

        # 5. Extract SPICY_LEVEL
        for pattern, spicy_code in self.SPICY_PATTERNS:
            if re.search(pattern, text):
                entities["spicy_level"] = spicy_code
                break

        # 6. Extract FLAVOR
        for pattern, flavor_code in self.FLAVOR_PATTERNS:
            if re.search(pattern, text):
                entities["flavor"] = flavor_code
                break

        # 7. Extract ALLERGEN
        for pattern, allergen_code in self.ALLERGEN_PATTERNS:
            if re.search(pattern, text):
                if any(
                    k in text
                    for k in ("dị ứng", "mẫn cảm", "kiêng", "kỵ", "thành phần gây dị ứng")
                ):
                    entities["allergen"] = allergen_code
                    break

        # 8. Extract FOOD_NAME and multi-item order quantities (e.g. "Cho tôi 2 phở bò và 1 trà đào")
        matched_food_items: List[Dict[str, Any]] = []
        occupied_spans: List[Tuple[int, int]] = []

        for alias, canonical_name in self.food_gazetteer:
            for match in re.finditer(rf"(?<!\w){re.escape(alias)}(?!\w)", text):
                start, end = match.span()
                if any(not (end <= s or start >= e) for s, e in occupied_spans):
                    continue
                occupied_spans.append((start, end))

                # Look immediately before the food name for a quantity
                prefix = text[max(0, start - 18) : start]
                qty_match = re.search(
                    r"\b(\d{1,2})\s*(?:tô|đĩa|phần|suất|ổ|ly|cốc|chén|cái|cuốn|món)?\s*$",
                    prefix,
                )
                item_qty = int(qty_match.group(1)) if qty_match else 1
                matched_food_items.append(
                    {
                        "food_name": canonical_name,
                        "alias_matched": alias,
                        "quantity": item_qty,
                        "start": start,
                    }
                )

        matched_food_items.sort(key=lambda x: x["start"])
        if matched_food_items:
            entities["food_name"] = matched_food_items[0]["food_name"]
            if len(matched_food_items) > 1 or any(i["quantity"] > 1 for i in matched_food_items):
                entities["food_items"] = [
                    {"food_name": i["food_name"], "quantity": i["quantity"]}
                    for i in matched_food_items
                ]
            entities["quantity"] = matched_food_items[0]["quantity"]

        # 9. Extract generic QUANTITY when no specific food name was matched (e.g. "Tìm cho tôi 2 món nước...")
        if "quantity" not in entities:
            generic_qty = re.search(
                r"\b(\d{1,2})\s*(?:món|phần|suất|tô|đĩa|ổ|ly)\b",
                text,
            )
            if generic_qty:
                entities["quantity"] = int(generic_qty.group(1))

        # 10. Extract INGREDIENT & EXCLUDED_INGREDIENT (only outside matched food_name spans unless explicitly negated)
        for phrase, canonical_ing in self.INGREDIENT_GAZETTEER:
            for match in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", text):
                start, end = match.span()
                # Check negation context before the ingredient ("không có thịt bò", "bỏ hành", "dị ứng đậu phộng")
                left_context = text[max(0, start - 28) : start]
                is_negated = bool(
                    re.search(
                        r"\b(không có|không chứa|không ăn|không lấy|bỏ|tránh|kiêng|ghét|dị ứng|loại trừ|không)\s*$",
                        left_context,
                    )
                )
                in_food_span = any(not (end <= s or start >= e) for s, e in occupied_spans)
                if is_negated:
                    entities["excluded_ingredient"] = canonical_ing
                    if "ingredient" not in entities:
                        entities["ingredient"] = canonical_ing
                    break
                elif not in_food_span and "ingredient" not in entities:
                    entities["ingredient"] = canonical_ing
                    break

        return entities

