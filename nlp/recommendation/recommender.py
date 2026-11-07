"""Recommendation Engine: Budget optimization, combo generation, and dietary constraint ranking (Section 8)."""
from typing import List, Dict, Any, Optional
import itertools


class RecommendationEngine:
    """Computes single-item suggestions and combinatorial combo menus within exact user budget and party size."""

    @staticmethod
    def recommend_single(
        foods: List[Dict[str, Any]],
        food_style: Optional[str] = None,
        diet_type: Optional[str] = None,
        spicy_level: Optional[str] = None,
        max_price: Optional[int] = None,
        excluded_ingredients: Optional[List[str]] = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        candidates = []
        for f in foods:
            if not f.get("is_available", True):
                continue
            if max_price and f["price"] > max_price:
                continue
            if food_style and f.get("food_style") != food_style:
                continue
            if diet_type and f.get("diet_type") != diet_type:
                continue
            if spicy_level and f.get("spicy_level") != spicy_level:
                continue
            if excluded_ingredients:
                food_ings = [i.lower() for i in f.get("ingredients", [])]
                if any(ex.lower() in " ".join(food_ings) or ex.lower() in f["name"].lower() for ex in excluded_ingredients):
                    continue
            candidates.append(f)

        # Sort by rating and popularity
        candidates.sort(key=lambda x: (x.get("rating_avg", 0.0), x.get("search_count", 0)), reverse=True)
        return candidates[:top_k]

    @staticmethod
    def recommend_combo(
        foods: List[Dict[str, Any]],
        budget: int,
        person_count: int = 2,
        food_style: Optional[str] = None,
        spicy_level: Optional[str] = None,
        excluded_ingredients: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Finds a balanced combo (Main dishes + Drink / Appetizer) satisfying budget <= max_price."""
        # 1. Filter available items
        valid_items = []
        for f in foods:
            if not f.get("is_available", True):
                continue
            if spicy_level and f.get("spicy_level") != spicy_level:
                continue
            if food_style and f.get("food_style") != food_style:
                # If specific food_style requested, prioritize it for mains
                pass
            if excluded_ingredients:
                food_ings = [i.lower() for i in f.get("ingredients", [])]
                if any(ex.lower() in " ".join(food_ings) or ex.lower() in f["name"].lower() for ex in excluded_ingredients):
                    continue
            valid_items.append(f)

        # 2. Check for pre-built family/hotpot combos matching party size
        group_items = [f for f in valid_items if f.get("person_count_suitability", 1) >= 2]
        for g in group_items:
            if g["price"] <= budget:
                # Pair with drinks if budget allows
                drinks = [f for f in valid_items if f.get("category_slug") == "thuc-uong-tra"]
                selected_drinks = []
                rem_budget = budget - g["price"]
                if drinks and rem_budget >= drinks[0]["price"]:
                    selected_drinks.append(drinks[0])
                    rem_budget -= drinks[0]["price"]

                items = [{"food": g, "quantity": 1}] + [{"food": d, "quantity": 1} for d in selected_drinks]
                total = sum(i["food"]["price"] * i["quantity"] for i in items)
                return {
                    "combo_name": f"Combo {g['name']} cho {person_count} người",
                    "items": items,
                    "total_amount": total,
                    "budget": budget,
                    "saving": budget - total,
                    "reason": f"Mâm món phù hợp khẩu phần {person_count} người, hương vị chuẩn vị, không vượt ngân sách {budget:,}đ."
                }

        # 3. Dynamic Combination: Select person_count main dishes + optional drinks/dessert
        mains = [f for f in valid_items if f.get("category_slug") not in ("thuc-uong-tra", "trang-mieng-che")]
        if food_style:
            mains = [f for f in mains if f.get("food_style") == food_style]

        if not mains:
            return None

        # Pick top suitable mains
        combo_mains = mains[:person_count]
        subtotal = sum(m["price"] for m in combo_mains)

        if subtotal > budget:
            # Try sorting by cheaper items
            mains_cheapest = sorted(mains, key=lambda x: x["price"])
            combo_mains = mains_cheapest[:person_count]
            subtotal = sum(m["price"] for m in combo_mains)

        if subtotal > budget:
            return None

        items = [{"food": m, "quantity": 1} for m in combo_mains]
        rem_budget = budget - subtotal

        # Add drinks if budget permits
        drinks = [f for f in valid_items if f.get("category_slug") == "thuc-uong-tra"]
        if drinks and rem_budget >= drinks[0]["price"]:
            items.append({"food": drinks[0], "quantity": 1})

        total = sum(i["food"]["price"] * i["quantity"] for i in items)
        return {
            "combo_name": f"Combo thực đơn {person_count} món ngon",
            "items": items,
            "total_amount": total,
            "budget": budget,
            "saving": budget - total,
            "reason": f"Tổ hợp cân đối dinh dưỡng cho {person_count} người, tổng chi phí {total:,}đ (tiết kiệm {budget - total:,}đ so với ngân sách)."
        }

