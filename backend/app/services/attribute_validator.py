"""Validation service for Food Attributes, Ingredients, and Allergen Safety rules."""
from typing import Dict, Iterable, List, Optional, Tuple
from backend.app.models.entities import (
    SINGLE_VALUED_ATTRIBUTE_GROUPS,
    VALID_ATTRIBUTE_GROUPS,
    VALID_ATTRIBUTE_SOURCES,
)


class AttributeValidationError(ValueError):
    """Raised when food attributes violate domain consistency rules."""


def validate_attribute_assignments(
    assignments: List[Tuple[str, str, str]],
    ingredient_vegetarian_flags: Optional[Iterable[bool]] = None,
    ingredient_vegan_flags: Optional[Iterable[bool]] = None,
    category_slug: Optional[str] = None,
) -> None:
    """Validate a list of (attribute_group, value_code, source_type) tuples for a single food item.

    Rules enforced:
    1. attribute_group must be in VALID_ATTRIBUTE_GROUPS.
    2. source_type must be in VALID_ATTRIBUTE_SOURCES (FIXED, CUSTOMIZABLE, DERIVED_FROM_RECIPE, UNKNOWN).
    3. Single-valued groups (FOOD_STYLE, DIET, SPICY_LEVEL, TEMPERATURE) cannot have two conflicting
       non-customizable values simultaneously on the same dish.
    4. A dish cannot be assigned DIET=VEGETARIAN if any of its ingredients is non-vegetarian.
       A dish cannot be assigned DIET=VEGAN if any of its ingredients is non-vegan.
    5. Category/Food-style consistency: beverages in 'thuc-uong-tra' must use FOOD_STYLE='DRINK',
       and desserts in 'trang-mieng-che' must use FOOD_STYLE='DESSERT'.
    """
    seen_single_valued: Dict[str, str] = {}

    for group, code, source in assignments:
        if group not in VALID_ATTRIBUTE_GROUPS:
            raise AttributeValidationError(f"Nhóm thuộc tính không hợp lệ: {group}")
        if source not in VALID_ATTRIBUTE_SOURCES:
            raise AttributeValidationError(f"Nguồn gốc thuộc tính không hợp lệ: {source}")

        if group in SINGLE_VALUED_ATTRIBUTE_GROUPS and source in ("FIXED", "DERIVED_FROM_RECIPE"):
            if group in seen_single_valued and seen_single_valued[group] != code:
                raise AttributeValidationError(
                    f"Mâu thuẫn thuộc tính đơn trị trong nhóm {group}: "
                    f"không thể gán đồng thời '{seen_single_valued[group]}' và '{code}'."
                )
            seen_single_valued[group] = code

        if group == "FOOD_STYLE":
            if category_slug == "thuc-uong-tra" and code != "DRINK":
                raise AttributeValidationError(
                    f"Đồ uống thuộc nhóm 'thuc-uong-tra' phải gán FOOD_STYLE='DRINK', không thể gán '{code}'."
                )
            if category_slug == "trang-mieng-che" and code != "DESSERT":
                raise AttributeValidationError(
                    f"Tráng miệng thuộc nhóm 'trang-mieng-che' phải gán FOOD_STYLE='DESSERT', không thể gán '{code}'."
                )

        if group == "DIET" and code == "VEGETARIAN" and ingredient_vegetarian_flags is not None:
            if not all(ingredient_vegetarian_flags):
                raise AttributeValidationError(
                    "Vi phạm quy tắc an toàn thực phẩm: Không thể gán nhãn CHAY (VEGETARIAN) "
                    "cho món ăn có chứa nguyên liệu mặn."
                )

        if group == "DIET" and code == "VEGAN" and ingredient_vegan_flags is not None:
            if not all(ingredient_vegan_flags):
                raise AttributeValidationError(
                    "Vi phạm quy tắc an toàn thực phẩm: Không thể gán nhãn THUẦN CHAY (VEGAN) "
                    "cho món ăn có chứa nguyên liệu từ động vật."
                )

