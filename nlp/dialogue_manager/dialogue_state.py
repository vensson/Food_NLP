"""Dialogue State Tracking (DST) Module for SmartFood AI (Section 7.4).

Maintains multi-turn conversational context:
- Accumulates constraints (e.g. food_style, budget, diet, spicy_level) across turns.
- Modifies constraints (e.g. "không cay nhé").
- Removes constraints (e.g. "thôi bỏ giới hạn giá đi").
- Negation handling (e.g. "không có thịt bò").
- References prior mentioned food items (e.g. "món đó có cay không?").
- Resets session context.
"""
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional
import json
import re


@dataclass
class DialogueState:
    food_name: Optional[str] = None
    last_referenced_food: Optional[str] = None
    food_style: Optional[str] = None
    diet_type: Optional[str] = None
    spicy_level: Optional[str] = None
    flavor: Optional[str] = None
    max_price: Optional[int] = None
    min_price: Optional[int] = None
    person_count: Optional[int] = None
    quantity: int = 1
    excluded_ingredients: List[str] = field(default_factory=list)
    included_ingredients: List[str] = field(default_factory=list)
    allergen_alert: Optional[str] = None
    cart_items: List[Dict[str, Any]] = field(default_factory=list)
    pending_order_confirmation: bool = False
    turn_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DialogueState":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class DialogueStateManager:
    """Manages dialogue state transitions, condition accumulation, and negation updates."""

    @classmethod
    def update_state(
        cls,
        current_state: DialogueState,
        intent: str,
        extracted_entities: Dict[str, Any],
        raw_text: str
    ) -> DialogueState:
        text = raw_text.lower()
        current_state.turn_count += 1

        # 1. Reset check
        if any(w in text for w in ("bắt đầu lại", "reset", "làm lại từ đầu", "tìm kiếm mới", "xóa hết điều kiện")):
            return DialogueState(turn_count=1)

        # 2. Clear budget condition: "thôi bỏ giới hạn giá đi", "bỏ giá đi", "không giới hạn tiền"
        if any(w in text for w in ("bỏ giới hạn giá", "bỏ giá", "không giới hạn giá", "không giới hạn tiền", "bỏ ngân sách")):
            current_state.max_price = None
            current_state.min_price = None

        # 3. Clear spice condition: "bỏ điều kiện cay"
        if "bỏ điều kiện cay" in text:
            current_state.spicy_level = None

        # 3.1 Clear or update diet conditions
        if any(w in text for w in ("bỏ ăn chay", "bỏ món chay", "bỏ điều kiện chay", "không ăn chay nữa")):
            current_state.diet_type = None
        elif any(w in text for w in ("món mặn", "đồ mặn", "ăn mặn")):
            current_state.diet_type = "NON_VEGETARIAN"
        elif any(w in text for w in ("món chay", "đồ chay", "ăn chay", "thuần chay")):
            current_state.diet_type = "VEGETARIAN"

        # 4. Accumulate or update constraints from extracted slots
        if "food_name" in extracted_entities:
            current_state.food_name = extracted_entities["food_name"]
            current_state.last_referenced_food = extracted_entities["food_name"]
        elif intent in ("FIND_FOOD", "RECOMMEND_FOOD", "ASK_FOOD_CATEGORY"):
            # When searching or browsing menu, clear locked single food_name
            current_state.food_name = None

        # Reset filters if asking for broad/top recommendations
        if any(w in text for w in ("ngon nhất", "bán chạy", "hot nhất", "phổ biến", "quán có gì ngon", "nên ăn gì")):
            if "min_price" not in extracted_entities:
                current_state.min_price = None
            if "max_price" not in extracted_entities:
                current_state.max_price = None
            if "spicy_level" not in extracted_entities:
                current_state.spicy_level = None
            if "food_style" not in extracted_entities:
                current_state.food_style = None
            if "diet_type" not in extracted_entities:
                current_state.diet_type = None
            current_state.food_name = None

        if "food_style" in extracted_entities:
            current_state.food_style = extracted_entities["food_style"]

        if "diet_type" in extracted_entities:
            current_state.diet_type = extracted_entities["diet_type"]

        if "spicy_level" in extracted_entities:
            current_state.spicy_level = extracted_entities["spicy_level"]

        if "flavor" in extracted_entities:
            current_state.flavor = extracted_entities["flavor"]

        if "max_price" in extracted_entities:
            current_state.max_price = extracted_entities["max_price"]
            if "min_price" not in extracted_entities:
                current_state.min_price = None

        if "min_price" in extracted_entities:
            current_state.min_price = extracted_entities["min_price"]
            if "max_price" not in extracted_entities:
                current_state.max_price = None

        if "person_count" in extracted_entities:
            current_state.person_count = extracted_entities["person_count"]

        if "quantity" in extracted_entities:
            current_state.quantity = extracted_entities["quantity"]

        # 5. Handle Negation: "Có món nào không có thịt bò không?"
        if "excluded_ingredient" in extracted_entities:
            ex = extracted_entities["excluded_ingredient"]
            if ex not in current_state.excluded_ingredients:
                current_state.excluded_ingredients.append(ex)
            current_state.included_ingredients = [
                i for i in current_state.included_ingredients if i.lower() != ex.lower()
            ]
        if "ingredient" in extracted_entities:
            ing = extracted_entities["ingredient"]
            if any(w in text for w in ("không có", "không chứa", "bỏ", "tránh", "kiêng", "dị ứng")):
                if ing not in current_state.excluded_ingredients:
                    current_state.excluded_ingredients.append(ing)
                current_state.included_ingredients = [
                    i for i in current_state.included_ingredients if i.lower() != ing.lower()
                ]
            elif ing.lower() not in {e.lower() for e in current_state.excluded_ingredients}:
                if ing not in current_state.included_ingredients:
                    current_state.included_ingredients.append(ing)

        # 6. Prior reference resolution: "món đó có cay không", "món này bao nhiêu tiền"
        if any(w in text for w in ("món đó", "món này", "nó có", "món vừa rồi")):
            if not extracted_entities.get("food_name") and current_state.last_referenced_food:
                current_state.food_name = current_state.last_referenced_food

        # 7. Order Confirmation Flag
        if intent == "CREATE_ORDER":
            current_state.pending_order_confirmation = True
        elif intent in ("ADD_TO_CART", "REMOVE_FROM_CART"):
            current_state.pending_order_confirmation = False

        return current_state

