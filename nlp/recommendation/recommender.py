"""Recommendation Engine: Budget optimization, combo generation, and dietary constraint ranking (Section 8)."""
from typing import List, Dict, Any, Optional
import itertools


class RecommendationEngine:
    """Computes single-item suggestions and combinatorial combo menus within exact user budget and party size."""

    ALLERGEN_FILTER_KEYWORDS: Dict[str, List[str]] = {
        "PEANUT": ["đậu phộng", "lạc"],
        "SHELLFISH": ["động vật có vỏ", "tôm", "cua", "ghẹ", "mắm ruốc", "nghêu", "ngao"],
        "SEAFOOD": ["hải sản", "nước mắm", "cá", "mực", "nghêu", "ngao", "tôm", "cua", "ghẹ", "mắm ruốc"],
        "GLUTEN": ["gluten", "lúa mì", "bột mì", "bánh mì", "mì"],
        "SOY": ["đậu nành", "đậu hũ", "tàu hũ", "xì dầu", "nước tương"],
        "EGG": ["trứng"],
        "DAIRY": ["sữa", "phô mai", "bơ sữa", "dairy", "caramen"],
        "SESAME": ["mè", "vừng", "dầu mè"],
    }

    FLAVOR_CODE_MAP: Dict[str, str] = {
        "SAVORY": "thơm ngon dậy vị",
        "SWEET": "ngọt dịu",
        "SOUR": "chua thanh",
        "SALTY": "đậm đà",
        "RICH": "béo ngậy",
    }

    @staticmethod
    def recommend_single(
        foods: List[Dict[str, Any]],
        food_style: Optional[str] = None,
        diet_type: Optional[str] = None,
        spicy_level: Optional[str] = None,
        flavor: Optional[str] = None,
        temperature: Optional[str] = None,
        meal_time: Optional[str] = None,
        max_price: Optional[int] = None,
        min_price: Optional[int] = None,
        excluded_ingredients: Optional[List[str]] = None,
        excluded_allergens: Optional[List[str]] = None,
        included_ingredients: Optional[List[str]] = None,
        keyword: Optional[str] = None,
        category_slug: Optional[str] = None,
        category_slugs: Optional[List[str]] = None,
        exclude_food_ids: Optional[List[int]] = None,
        include_drinks: bool = False,
        top_k: int = 5,
        sort_by: str = "rating"
    ) -> List[Dict[str, Any]]:
        candidates = []
        exclude_id_set = set(exclude_food_ids or [])
        for f in foods:
            if not f.get("is_available", True):
                continue
            if exclude_id_set and f.get("id") in exclude_id_set:
                continue
            if max_price and f["price"] > max_price:
                continue
            if min_price and f["price"] < min_price:
                continue
            if temperature and f.get("temperature") != temperature:
                continue
            if meal_time and not any(meal_time.lower() in m.lower() for m in f.get("meal_times", [])):
                continue

            is_drink = f.get("category_slug") == "thuc-uong-tra" or f.get("food_style") == "DRINK"

            # Separate food vs drinks strictly unless user asked for drinks
            if food_style == "DRINK" or category_slug == "thuc-uong-tra":
                if not is_drink:
                    continue
            elif not include_drinks and is_drink:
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
            if category_slugs and f.get("category_slug") not in category_slugs:
                continue

            if food_style:
                if food_style == "SOUP":
                    # Món nước: noodle soup / soup dishes, excluding beverage/tea & dessert
                    if f.get("food_style") != "SOUP" or is_drink or f.get("category_slug") == "trang-mieng-che":
                        continue
                elif food_style == "DRINK":
                    if not is_drink:
                        continue
                elif food_style == "DESSERT":
                    if f.get("food_style") != "DESSERT" and f.get("category_slug") != "trang-mieng-che":
                        continue
                elif f.get("food_style") != food_style:
                    continue

            if spicy_level and f.get("spicy_level") != spicy_level:
                continue

            # Excluded ingredients & allergens
            food_ings = [i.lower() for i in f.get("ingredients", [])]
            food_algs = [a.lower() for a in f.get("allergens", [])]
            all_ing_text = " ".join(food_ings) + " " + " ".join(food_algs) + " " + f["name"].lower()

            if excluded_ingredients:
                if any(ex.lower() in all_ing_text for ex in excluded_ingredients):
                    continue

            if excluded_allergens:
                violated_alg = False
                for alg_code in excluded_allergens:
                    kws = RecommendationEngine.ALLERGEN_FILTER_KEYWORDS.get(alg_code, [])
                    if any(kw in all_ing_text for kw in kws):
                        violated_alg = True
                        break
                if violated_alg:
                    continue

            # Included ingredients (e.g. gà, bò, tôm, nấm)
            if included_ingredients:
                import re
                f_name = f["name"].lower()
                # Avoid matching "trứng gà" when searching for meat "thịt gà"
                f_name_no_egg = f_name.replace("trứng gà", "").replace("trứng vịt", "")
                matched_inc = False
                for inc in included_ingredients:
                    inc_l = inc.lower()
                    clean_inc = inc_l.replace("thịt ", "").strip()
                    if any(inc_l in i for i in food_ings):
                        matched_inc = True
                        break
                    name_to_check = f_name_no_egg if inc_l == "thịt gà" else f_name
                    if re.search(rf"\b{re.escape(clean_inc)}\b", name_to_check):
                        matched_inc = True
                        break
                    # Support general ingredient concepts like "nấm" matching "nấm hương", "nấm đùi gà", "nấm rơm"
                    if inc_l == "nấm hương" and any("nấm" in i for i in food_ings):
                        matched_inc = True
                        break
                if not matched_inc:
                    continue

            # Keyword filtering (e.g. trà, cà phê, bún, phở, cơm)
            if keyword:
                kw = keyword.lower()
                all_text = f["name"].lower() + " " + f.get("category_slug", "") + " " + f.get("description", "").lower()
                if kw not in all_text:
                    continue

            candidates.append(f)

        # If searching by keyword (e.g. "bún", "phở"), prefer items whose dish NAME actually matches
        # over items that only mention the keyword incidentally in their description.
        if keyword and candidates:
            import re as _re
            kw = keyword.lower()
            name_matches = [
                f for f in candidates
                if _re.search(rf"(?<!\w){_re.escape(kw)}(?!\w)", f["name"].lower())
            ]
            if name_matches:
                candidates = name_matches

        def _kw_tier(item: Dict[str, Any]) -> int:
            if not keyword:
                return 0
            nl = item["name"].lower()
            kw = keyword.lower()
            if nl.startswith(kw):
                return 2
            if kw in nl:
                return 1
            return 0

        # Helper priority keys:
        # 1. When diet_type == 'VEGETARIAN', rank plant-only VEGAN & savory mains ahead of egg/dairy & desserts
        # 2. When flavor is requested (e.g. SAVORY/'thanh đạm'), boost matching flavor dishes
        target_flavor_vi = RecommendationEngine.FLAVOR_CODE_MAP.get(flavor or "", "")

        def _flavor_hit(item: Dict[str, Any]) -> int:
            if not target_flavor_vi:
                return 0
            return 1 if any(target_flavor_vi in fl.lower() for fl in item.get("flavors", [])) else 0

        def _veg_tier(item: Dict[str, Any]) -> int:
            if diet_type not in ("VEGETARIAN", "VEGAN"):
                return 0
            # Higher is better: 3=am-thuc-chay & VEGAN, 2=other VEGAN savory, 1=VEGETARIAN savory, 0=dessert
            is_dessert = item.get("category_slug") == "trang-mieng-che" or item.get("food_style") == "DESSERT"
            if is_dessert:
                return 0
            if item.get("diet_type") == "VEGAN":
                return 3 if item.get("category_slug") == "am-thuc-chay" else 2
            return 1

        # Sort by criterion
        if sort_by == "best_seller":
            candidates.sort(
                key=lambda x: (_kw_tier(x), _veg_tier(x), _flavor_hit(x), x.get("search_count", 0), x.get("rating_avg", 0.0)),
                reverse=True,
            )
        elif sort_by == "price_asc":
            candidates.sort(
                key=lambda x: (x.get("price", 0), -_kw_tier(x), -_veg_tier(x), -x.get("rating_avg", 0.0))
            )
        elif sort_by == "price_desc":
            candidates.sort(
                key=lambda x: (x.get("price", 0), _kw_tier(x), _veg_tier(x), x.get("rating_avg", 0.0)),
                reverse=True,
            )
        else:
            candidates.sort(
                key=lambda x: (_kw_tier(x), _veg_tier(x), _flavor_hit(x), x.get("rating_avg", 0.0), x.get("search_count", 0)),
                reverse=True,
            )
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

