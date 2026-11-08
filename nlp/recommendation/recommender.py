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
        min_price: Optional[int] = None,
        excluded_ingredients: Optional[List[str]] = None,
        included_ingredients: Optional[List[str]] = None,
        keyword: Optional[str] = None,
        category_slug: Optional[str] = None,
        top_k: int = 5,
        sort_by: str = "rating"
    ) -> List[Dict[str, Any]]:
        candidates = []
        for f in foods:
            if not f.get("is_available", True):
                continue
            if max_price and f["price"] > max_price:
                continue
            if min_price and f["price"] < min_price:
                continue

            # Dietary filter
            if diet_type:
                f_diet = f.get("diet_type")
                if diet_type == "VEGAN":
                    if f_diet != "VEGAN":
                        continue
                elif diet_type == "VEGETARIAN":
                    if f_diet not in ("VEGETARIAN", "VEGAN"):
                        continue
                elif diet_type == "NON_VEGETARIAN":
                    if f_diet in ("VEGETARIAN", "VEGAN"):
                        continue

            # Category or specific food style
            if category_slug and f.get("category_slug") != category_slug:
                continue

            if food_style:
                if food_style == "SOUP":
                    # Món nước: noodle soup / soup dishes, excluding beverage/tea
                    if f.get("food_style") != "SOUP" or f.get("category_slug") in ("thuc-uong-tra", "trang-mieng-che"):
                        continue
                elif food_style == "DRINK":
                    # Đồ uống / giải khát
                    if f.get("category_slug") not in ("thuc-uong-tra", "trang-mieng-che"):
                        continue
                elif f.get("food_style") != food_style:
                    continue

            if spicy_level and f.get("spicy_level") != spicy_level:
                continue

            # Excluded ingredients
            if excluded_ingredients:
                food_ings = [i.lower() for i in f.get("ingredients", [])]
                all_text = " ".join(food_ings) + " " + f["name"].lower()
                if any(ex.lower() in all_text for ex in excluded_ingredients):
                    continue

            # Included ingredients (e.g. gà, bò, tôm)
            if included_ingredients:
                import re
                food_ings = [i.lower() for i in f.get("ingredients", [])]
                f_name = f["name"].lower()
                matched_inc = False
                for inc in included_ingredients:
                    inc_l = inc.lower()
                    clean_inc = inc_l.replace("thịt ", "").strip()
                    if any(inc_l in i for i in food_ings):
                        matched_inc = True
                        break
                    if re.search(rf"\b{re.escape(clean_inc)}\b", f_name):
                        matched_inc = True
                        break
                if not matched_inc:
                    continue

            # Keyword filtering (e.g. trà, cà phê, nấm, sườn)
            if keyword:
                kw = keyword.lower()
                all_text = f["name"].lower() + " " + f.get("category_slug", "") + " " + f.get("description", "").lower()
                if kw not in all_text:
                    continue

            candidates.append(f)

        # Sort by criterion
        if sort_by == "best_seller":
            candidates.sort(key=lambda x: (x.get("search_count", 0), x.get("rating_avg", 0.0)), reverse=True)
        elif sort_by == "price_asc":
            candidates.sort(key=lambda x: x.get("price", 0))
        else:
            candidates.sort(key=lambda x: (x.get("rating_avg", 0.0), x.get("search_count", 0)), reverse=True)
        return candidates[:top_k]

    @staticmethod
    def recommend_combo(
        foods: List[Dict[str, Any]],
        budget: int,
        person_count: int = 2,
        food_style: Optional[str] = None,
        diet_type: Optional[str] = None,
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

            # Diet constraint check
            if diet_type:
                f_diet = f.get("diet_type")
                if diet_type == "VEGAN" and f_diet != "VEGAN":
                    continue
                elif diet_type == "VEGETARIAN" and f_diet not in ("VEGETARIAN", "VEGAN"):
                    continue
                elif diet_type == "NON_VEGETARIAN" and f_diet in ("VEGETARIAN", "VEGAN"):
                    continue

            if excluded_ingredients:
                food_ings = [i.lower() for i in f.get("ingredients", [])]
                if any(ex.lower() in " ".join(food_ings) or ex.lower() in f["name"].lower() for ex in excluded_ingredients):
                    continue
            valid_items.append(f)

        # 2. Check for pre-built family/hotpot combos matching party size
        group_items = [
            f for f in valid_items
            if f.get("person_count_suitability", 1) >= 2
            and f.get("category_slug") not in ("thuc-uong-tra", "trang-mieng-che")
        ]
        candidate_groups = [g for g in group_items if g["price"] <= budget]
        if candidate_groups:
            # Sort by party size match, closeness to budget, and high rating
            candidate_groups.sort(
                key=lambda g: (
                    abs(g.get("person_count_suitability", 2) - person_count),
                    abs(g["price"] - budget),
                    -g.get("rating_avg", 0.0)
                )
            )
            g = candidate_groups[0]
            rem_budget = budget - g["price"]
            drinks = [f for f in valid_items if f.get("category_slug") == "thuc-uong-tra"]
            selected_drinks = []
            if drinks:
                drink_choice = drinks[0]
                if drink_choice["price"] > 0:
                    max_d = min(person_count, rem_budget // drink_choice["price"])
                    if max_d > 0:
                        selected_drinks.append({"food": drink_choice, "quantity": int(max_d)})

            items = [{"food": g, "quantity": 1}] + selected_drinks
            total = sum(i["food"]["price"] * i["quantity"] for i in items)
            diet_desc = " thuần chay thanh đạm" if diet_type in ("VEGETARIAN", "VEGAN") else (" món mặn thịnh soạn" if diet_type == "NON_VEGETARIAN" else "")
            return {
                "combo_name": f"Combo {g['name']}{diet_desc} cho {person_count} người",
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
        mains_sorted = sorted(mains, key=lambda x: (-x.get("rating_avg", 0.0), x["price"]))
        combo_mains = mains_sorted[:person_count]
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
            num_d = min(person_count, rem_budget // drinks[0]["price"])
            if num_d > 0:
                items.append({"food": drinks[0], "quantity": int(num_d)})

        total = sum(i["food"]["price"] * i["quantity"] for i in items)
        diet_desc = " chay" if diet_type in ("VEGETARIAN", "VEGAN") else (" mặn" if diet_type == "NON_VEGETARIAN" else "")
        return {
            "combo_name": f"Combo thực đơn {person_count} món ngon{diet_desc}",
            "items": items,
            "total_amount": total,
            "budget": budget,
            "saving": budget - total,
            "reason": f"Tổ hợp cân đối dinh dưỡng cho {person_count} người, tổng chi phí {total:,}đ (tiết kiệm {budget - total:,}đ so với ngân sách)."
        }

