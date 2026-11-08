"""FoodBot: Goal-oriented culinary chatbot following Lab 09 Conversational NLP architecture.

Pipeline:
1. Intent Classification: TF-IDF + Logistic Regression / LinearSVC with confidence calibration.
2. Slot Extraction: Rule/Regex extracting (food_name, quantity, address, notes).
3. Dialogue State Tracking (DST): Finite State Machine (idle -> collecting -> confirming).
4. Error Handling & Robustness:
   - Missing slot questioning (asks one missing slot at a time).
   - Global cancellation at ANY state.
   - Confirmation step with explicit affirm/deny branching.
   - Out-of-domain and GIF request detection.
   - Contextual capturing of partial answers.
"""
from __future__ import annotations
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

SLOT_KEYS = ('food_name', 'quantity', 'address')
SLOT_QUESTIONS = {
    'food_name': 'Bạn muốn đặt món ăn hoặc thức uống nào ạ?',
    'quantity': 'Bạn muốn đặt số lượng bao nhiêu (tô/suất/phần/ly) ạ?',
    'address': 'Bạn muốn giao đến địa chỉ hoặc phòng/bàn nào ạ?',
}

NUMBER_WORDS = {
    'một': 1, 'hai': 2, 'ba': 3, 'bốn': 4, 'năm': 5,
    'sáu': 6, 'bảy': 7, 'tám': 8, 'chín': 9, 'mười': 10
}

KNOWN_FOODS = [
    "phở bò tái nạm", "phở bò", "phở gà", "phở gà ta lá chanh", "bún bò huế",
    "bún riêu cua đồng", "bún riêu", "cơm tấm sườn bì chả", "cơm tấm",
    "cơm gà xối mỡ", "cơm gà", "bún chả hà nội", "bún chả",
    "trà đào cam sả", "trà đào", "cà phê sữa đá", "cà phê", "bánh xèo tôm thịt",
    "bánh xèo", "hủ tiếu nam vang", "hủ tiếu", "bún mọc", "lẩu thái hải sản",
    "lẩu thái", "bánh flan", "chè hạt sen", "gỏi cuốn tôm thịt", "gỏi cuốn"
]

FEATURED_MENU = [
    ("Phở Bò Tái Nạm Truyền Thống", 55000),
    ("Phở Gà Ta Lá Chanh", 48000),
    ("Bún Bò Huế Giò Heo", 65000),
    ("Bún Riêu Cua Đồng Đậu Hũ", 45000),
    ("Cơm Tấm Sườn Bì Chả Trứng", 55000),
    ("Cơm Gà Xối Mỡ Giòn Rụm", 49000),
    ("Trà Đào Cam Sả Mát Lạnh", 32000),
    ("Cà Phê Sữa Đá Phin", 25000),
]


def normalize(text: str) -> str:
    """NFC normalization and whitespace collapse."""
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', str(text)).strip()).lower()


def clean_place(text: str) -> str:
    """Clean delivery address from noise words."""
    t = re.sub(r'^(?:giao\s+(?:tới|đến|về)|đến|tới|ở|tại)\s+', '', text, flags=re.IGNORECASE)
    t = re.sub(r'[?.!,;]+$', '', t).strip()
    return t


def extract_slots(text: str) -> Dict[str, Any]:
    """TASK 2: Extract food_name, quantity, address, and notes using Regex and Rules."""
    result: Dict[str, Any] = {}
    raw = unicodedata.normalize('NFC', str(text)).strip()
    lower = raw.lower()

    # 1. Extract Quantity
    # Word quantities like "hai tô", "một phần"
    for word, val in NUMBER_WORDS.items():
        if re.search(rf'\b{word}\s*(?:tô|suất|phần|đĩa|ly|cốc|bát|ổ|món)?\b', lower):
            result['quantity'] = val
            break
    if 'quantity' not in result:
        num_m = re.search(r'\b(\d{1,2})\s*(?:tô|suất|phần|đĩa|ly|cốc|bát|ổ|món)?\b', lower)
        if num_m:
            result['quantity'] = int(num_m.group(1))

    # 2. Extract Notes (khẩu vị / ghi chú)
    notes_matches = []
    if re.search(r'\b(không\s+hành|k\s+hanh|ko\s+hành|bỏ\s+hành)\b', lower):
        notes_matches.append('không hành')
    if re.search(r'\b(không\s+cay|k\s+cay|ko\s+cay)\b', lower):
        notes_matches.append('không cay')
    elif re.search(r'\b(ít\s+cay|hơi\s+cay|cay\s+nhẹ)\b', lower):
        notes_matches.append('ít cay')
    elif re.search(r'\b(nhiều\s+ớt|cay\s+nồng|thật\s+cay)\b', lower):
        notes_matches.append('cay nhiều')
    if re.search(r'\b(ăn\s+chay|món\s+chay)\b', lower):
        notes_matches.append('ăn chay')
    if notes_matches:
        result['notes'] = ', '.join(notes_matches)

    # 3. Extract Food Name
    for food in KNOWN_FOODS:
        if food in lower:
            result['food_name'] = food.title()
            break

    if 'food_name' not in result:
        # Pattern like: "đặt X giao tới Y" or "cho tôi X"
        food_pat = re.search(
            r'(?:đặt|cho\s+(?:tôi|mình)?|lấy|mua|gọi|order)\s+(?:\d+\s+)?(?:tô|suất|phần|đĩa|ly|cốc|bát)?\s*([a-zA-Z0-9_\s\u00C0-\u024F\u1EA0-\u1EF9]+?)(?:\s+(?:không\s+hành|ít\s+cay|giao|đến|tới|về)|\s*$)',
            lower,
        )
        if food_pat:
            candidate = food_pat.group(1).strip()
            # Exclude command noise
            if candidate and candidate not in ('món', 'đồ ăn', 'thức ăn', 'hàng'):
                result['food_name'] = candidate.title()

    # 4. Extract Address
    addr_match = re.search(r'(?:giao\s+(?:tới|đến|về)|ship\s+(?:tới|đến|về)|đến|tới)\s+(?P<address>[a-zA-Z0-9_\s\u00C0-\u024F\u1EA0-\u1EF9\.,/-]+)', raw, flags=re.IGNORECASE)
    if addr_match:
        addr = addr_match.group('address').strip()
        # Clean off trailing notes
        addr = re.sub(r'\s+(?:nhé|nha|ạ|giúp|luôn).*$', '', addr, flags=re.IGNORECASE)
        result['address'] = clean_place(addr)

    return result


def next_missing_slot(slots: Dict[str, Any]) -> Optional[str]:
    """TASK 3A: Return first missing required slot according to SLOT_KEYS."""
    for key in SLOT_KEYS:
        if not slots.get(key):
            return key
    return None


def predict_intent(model, text: str) -> Tuple[str, float]:
    """Return predicted intent label and probability."""
    norm_text = normalize(text)
    clf = model.named_steps.get("clf") if hasattr(model, "named_steps") else model
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([norm_text])[0]
        i = int(probs.argmax())
        return str(model.classes_[i]), float(probs[i])
    pred = model.predict([norm_text])[0]
    return str(pred), 1.0


class FoodBot:
    """Finite State Machine Conversational Agent for Food Ordering (Lab 09 Architecture)."""

    def __init__(self, intent_model, min_confidence: float = 0.25):
        self.intent_model = intent_model
        self.min_confidence = min_confidence
        self.reset()

    def reset(self) -> None:
        """Reset state machine and slot memory."""
        self.slots = {k: None for k in SLOT_KEYS}
        self.notes: Optional[str] = None
        self.state: str = 'idle'  # 'idle' | 'collecting' | 'confirming'
        self.expected_slot: Optional[str] = None

    def _ask_next(self) -> str:
        """Advance to next question or confirmation step."""
        missing = next_missing_slot(self.slots)
        if missing is None:
            self.state = 'confirming'
            self.expected_slot = None
            notes_str = f" ({self.notes})" if self.notes else ""
            return (
                f"Xác nhận đơn hàng (Mô phỏng): {self.slots['quantity']} suất {self.slots['food_name']}{notes_str} "
                f"giao tới {self.slots['address']}. Bạn đồng ý chốt đơn hay muốn hủy?"
            )
        self.state = 'collecting'
        self.expected_slot = missing
        return SLOT_QUESTIONS[missing]

    def _capture_answer(self, text: str) -> None:
        """TASK 3B: Context-aware slot capture during collecting state."""
        extracted = extract_slots(text)
        if extracted.get('notes'):
            self.notes = extracted['notes']
        for k in ('food_name', 'quantity', 'address'):
            if extracted.get(k):
                self.slots[k] = extracted[k]

        key = self.expected_slot
        if key and not self.slots.get(key):
            t_clean = clean_place(text)
            if key == 'quantity':
                for word, val in NUMBER_WORDS.items():
                    if word in t_clean.lower():
                        self.slots[key] = val
                        break
                if not self.slots.get(key):
                    num_m = re.search(r'\d+', t_clean)
                    if num_m:
                        self.slots[key] = int(num_m.group(0))
                    else:
                        self.slots[key] = 1
            elif key == 'food_name':
                self.slots[key] = t_clean.title()
            elif key == 'address':
                self.slots[key] = t_clean

    def _handle_confirmation(self, text: str) -> str:
        """TASK 4A: Branching on user confirmation/denial in confirming state."""
        t = normalize(text)
        yes = {'đồng ý', 'vâng', 'ừ', 'ok', 'xác nhận', 'chốt', 'được', 'có', 'đúng rồi', 'chốt đơn', 'chính xác'}
        no = {'không', 'không đồng ý', 'chưa', 'sai rồi', 'thôi', 'hủy', 'bỏ'}

        if t in yes or any(y in t for y in yes):
            notes_str = f" ({self.notes})" if self.notes else ""
            summary = (
                f"Đã xác nhận đặt món thành công (Mô phỏng. Không có đơn hàng thật): {self.slots['quantity']} suất "
                f"{self.slots['food_name']}{notes_str} giao đến {self.slots['address']}. Cảm ơn bạn đã trải nghiệm!"
            )
            self.reset()
            return summary

        if t in no or any(n in t for n in no):
            self.reset()
            return 'Đã hủy yêu cầu đặt món theo lựa chọn của bạn.'

        return 'Bạn vui lòng trả lời “đồng ý” để chốt đơn hoặc “hủy” để hủy yêu cầu nhé.'

    def respond(self, text: str) -> str:
        """Main dialog management entry point with out-of-domain and GIF guardrails."""
        t = normalize(text)
        if not t:
            return 'Bạn hãy nhập yêu cầu hoặc tên món ăn để FoodBot hỗ trợ nhé.'

        # 1. Detect GIF / Image queries immediately
        if any(w in t for w in ('[gif]', 'gif', 'gửi ảnh', 'cho xem ảnh', 'hình ảnh', 'meme', 'sticker')):
            return (
                'Dạ FoodBot hiện tại hoạt động dưới dạng văn bản và chưa hỗ trợ gửi hình ảnh/GIF. '
                'Bạn có thể gõ "Xem menu" để tham khảo danh sách các món ăn của nhà hàng ạ!'
            )

        # 2. Global cancellation command takes precedence at any state
        if t in {'hủy', 'huỷ', 'hủy đơn', 'hủy đặt món', 'hủy yêu cầu', 'thôi hủy đi', 'không đặt nữa', 'thôi bỏ đi'}:
            was_active = self.state != 'idle'
            self.reset()
            return 'Đã hủy yêu cầu đặt món mô phỏng.' if was_active else 'Hiện chưa có yêu cầu nào đang chờ để hủy.'

        # 3. State-dependent handling
        if self.state == 'confirming':
            return self._handle_confirmation(text)

        if self.state == 'collecting':
            self._capture_answer(text)
            return self._ask_next()

        # 4. State is IDLE: Classify Intent
        label, confidence = predict_intent(self.intent_model, text)

        # Keyword booster for order intents
        booking_keyword = bool(re.search(r'\b(đặt\s+(?:món|cơm|phở|bún|hàng|đồ\s*ăn)|gọi\s+(?:món|đồ\s*ăn)|order|ship)\b', t))

        if (label == 'order_food' and confidence >= self.min_confidence) or booking_keyword:
            extracted = extract_slots(text)
            if extracted.get('notes'):
                self.notes = extracted['notes']
            self.slots.update({k: v for k, v in extracted.items() if k in SLOT_KEYS})
            return self._ask_next()

        # Out of Domain & Low Confidence Fallback
        if label == 'out_of_scope' or confidence < self.min_confidence:
            return (
                'FoodBot là trợ lý ẩm thực của nhà hàng. Em chưa hiểu rõ câu hỏi này. '
                'Bạn có thể nói: “Xem menu”, “Tìm món dưới 50k”, hoặc “Đặt 2 phở bò tới KTX” nhé!'
            )

        if label in {'greet', 'help'}:
            return (
                'Xin chào! Em là FoodBot — trợ lý tư vấn thực đơn và đặt món thông minh. '
                'Anh/chị có thể nói “Xem menu”, “Hỏi giá phở bò”, hoặc “Đặt món” để em hỗ trợ ạ.'
            )

        if label == 'goodbye':
            return 'Tạm biệt quý khách! Chúc bạn một ngày ngon miệng và tràn đầy năng lượng!'

        if label == 'ask_menu':
            menu_lines = [f"• {name}: {price:,}đ" for name, price in FEATURED_MENU]
            return "Thực đơn món ngon nổi bật hôm nay:\n" + "\n".join(menu_lines) + "\n\nBạn muốn đặt món nào ạ?"

        if label == 'ask_price':
            for name, price in FEATURED_MENU:
                if any(w in t for w in name.lower().split()[:2]):
                    return f"Món {name} hiện có giá niêm yết là {price:,} đồng/suất ạ."
            return "Dạ các món ăn tại quán có giá dao động từ 25.000đ đến 65.000đ. Bạn muốn hỏi giá món cụ thể nào ạ?"

        if label == 'find_food':
            if any(w in t for w in ('không cay', 'k cay', 'thanh đạm', 'nước')):
                return "Quán có món nước thanh mát, không cay rất được ưa chuộng: Phở Bò Tái Nạm (55k) và Phở Gà Ta Lá Chanh (48k). Bạn muốn đặt thử không ạ?"
            if any(w in t for w in ('dưới 50k', '50k', 'rẻ')):
                return "Các món ngon dưới 50k: Phở Gà Ta Lá Chanh (48k), Bún Riêu Cua (45k), Cơm Gà Xối Mỡ (49k). Bạn chọn món nào ạ?"
            return "Hôm nay quán có Phở Bò Tái Nạm, Cơm Tấm Sườn Bì Chả và Bún Bò Huế đặc biệt ngon. Bạn muốn thưởng thức món nào ạ?"

        return 'FoodBot chỉ hỗ trợ tư vấn thực đơn và đặt món. Bạn hãy thử nói “Xem menu” hoặc “Đặt món” nhé.'

