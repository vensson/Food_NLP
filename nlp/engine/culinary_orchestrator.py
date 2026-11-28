"""Pure-Python NLP culinary evaluation logic shared between Rasa Actions and ChatbotService."""
import re
from typing import Any, Dict, List, Optional, Tuple
from nlp.dialogue_manager.dialogue_state import DialogueState
from nlp.recommendation.recommender import RecommendationEngine


GENERIC_CART_KEYWORDS: List[str] = [
    "bánh mì",
    "hủ tiếu",
    "cà phê",
    "bánh xèo",
    "cánh gà",
    "đậu hũ",
    "nước dừa",
    "phở",
    "bún",
    "cơm",
    "miến",
    "mì",
    "gỏi",
    "lẩu",
    "chè",
    "trà",
]

KEYWORD_SEARCH_PATTERNS: List[Tuple[str, str]] = [
    ("bánh mì", r"\b(?:bánh mì|bánh mỳ)\b"),
    ("hủ tiếu", r"\bhủ tiếu\b"),
    ("cà phê", r"\b(?:cà phê|cafe)\b"),
    ("phở", r"\bphở\b"),
    ("bún", r"\bbún\b"),
    ("cơm", r"\bcơm\b"),
    ("miến", r"\bmiến\b"),
    ("mì", r"\bmì\b"),
    ("gỏi", r"\bgỏi\b"),
    ("lẩu", r"\blẩu\b"),
    ("chè", r"\bchè\b"),
    ("trà", r"\btrà\b"),
]

INGREDIENT_KEYWORD_PATTERNS: List[Tuple[str, str]] = [
    ("thịt gà", r"\b(?:liên quan đến gà|liên quan tới gà|món gà|thịt gà|về gà|gà)\b(?!\s+(?:rán kfc|quay bắc kinh|tây))"),
    ("thịt bò", r"\b(?:liên quan đến bò|liên quan tới bò|món bò|thịt bò|về bò|bò)\b(?!\s+(?:kobe|wagyu|nhật|nhật bản|mỹ|úc|bít tết|hầm rượu vang|lúc lắc|né))"),
    ("tôm tươi", r"\b(?:liên quan đến tôm|món tôm|tôm tươi|tôm)\b(?!\s+(?:hùm alaska|hùm))"),
    ("cá", r"\b(?:liên quan đến cá|món cá|cá lóc|chả cá)\b(?!\s+(?:hồi na uy|ngừ đại dương))"),
]

MEAT_OR_SEAFOOD_SET = {
    "thịt bò", "gầu bò", "bò viên", "thịt gà", "thịt heo",
    "sườn heo", "giò heo", "chả lụa", "tôm tươi", "mực tươi",
    "cua đồng", "cá lóc", "chả cá thu", "nghêu", "cá",
}


def resolve_add_to_cart_plan(
    raw_message: str,
    extracted_entities: Dict[str, Any],
    updated_state: DialogueState,
    all_foods: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Determines whether ADD_TO_CART targets exact dishes, anaphora, or an ambiguous category."""
    raw_lower = raw_message.lower()
    items_to_add = list(extracted_entities.get("food_items", []))
    if not items_to_add and extracted_entities.get("food_name"):
        items_to_add = [
            {
                "food_name": extracted_entities["food_name"],
                "quantity": extracted_entities.get("quantity", 1),
            }
        ]
    elif (
        not items_to_add
        and updated_state.food_name
        and any(w in raw_lower for w in ("món đó", "món này", "món vừa rồi", "nó"))
    ):
        items_to_add = [{"food_name": updated_state.food_name, "quantity": updated_state.quantity}]

    if items_to_add:
        return {"mode": "EXACT_ITEMS", "items": items_to_add}

    # Resolve ordinal references against recently suggested dishes ("thêm món đầu", "lấy món số 2")
    suggested_names = getattr(updated_state, "last_suggested_food_names", []) or []
    if suggested_names:
        if re.search(r"\b(?:món\s+)?đầu(?:\s+tiên)?\b", raw_lower):
            return {"mode": "EXACT_ITEMS", "items": [{"food_name": suggested_names[0], "quantity": extracted_entities.get("quantity", 1)}]}
        ord_m = re.search(r"\b(?:món\s+)?(?:số|thứ)\s*([1-4])\b", raw_lower)
        if ord_m:
            idx = int(ord_m.group(1)) - 1
            if 0 <= idx < len(suggested_names):
                return {"mode": "EXACT_ITEMS", "items": [{"food_name": suggested_names[idx], "quantity": extracted_entities.get("quantity", 1)}]}

    for kw in GENERIC_CART_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", raw_lower):
            candidates = [
                f
                for f in all_foods
                if f.get("is_available", True)
                and re.search(rf"\b{re.escape(kw)}\b", f["name"].lower())
            ]
            if len(candidates) == 1:
                return {
                    "mode": "EXACT_ITEMS",
                    "items": [{"food_name": candidates[0]["name"], "quantity": extracted_entities.get("quantity", 1)}],
                }
            if len(candidates) > 1:
                return {"mode": "MULTIPLE_MATCHES", "keyword": kw, "candidates": candidates}

    return {"mode": "NOT_FOUND"}


def resolve_remove_food_match(
    raw_message: str,
    extracted_entities: Dict[str, Any],
    updated_state: DialogueState,
    all_foods: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    target_del = extracted_entities.get("food_name") or updated_state.food_name
    if not target_del:
        m_del = re.search(
            r"\b(?:hủy|huỷ|bỏ|xóa|xoá|bớt|trừ)\s+(?:món\s+|phần\s+|tô\s+|suất\s+|đĩa\s+|ly\s+)?([a-zA-Z0-9_\s\u00C0-\u024F\u1EA0-\u1EF9]+)",
            raw_message,
            re.IGNORECASE,
        )
        if m_del:
            target_del = m_del.group(1).strip()

    if not target_del:
        return None

    target_del = re.sub(
        r"[-–—]?\s*\d+(?:[.,]\d+)?\s*(?:k|đ|đồng|vnd)?\s*$",
        "",
        target_del,
        flags=re.IGNORECASE,
    ).strip()
    return next(
        (
            f
            for f in all_foods
            if target_del.lower() in f["name"].lower()
            or f["slug"] in target_del.lower()
            or f["name"].lower() in target_del.lower()
        ),
        None,
    )


def evaluate_find_or_recommend_food(
    raw_message: str,
    extracted_entities: Dict[str, Any],
    updated_state: DialogueState,
    all_foods: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Executes FIND_FOOD / RECOMMEND_FOOD with contradiction, clarification, anti-hallucination, and superlatives."""
    sql_data: Dict[str, Any] = {"foods": []}
    raw_lower = raw_message.lower()

    is_most_expensive = any(
        w in raw_lower for w in ("đắt nhất", "mắc nhất", "giá cao nhất", "cao tiền nhất")
    )
    is_cheapest = any(
        w in raw_lower for w in ("rẻ nhất", "giá thấp nhất", "thấp tiền nhất", "ít tiền nhất", "tiết kiệm nhất")
    )
    sort_by = "rating"
    if is_most_expensive:
        sort_by = "price_desc"
    elif is_cheapest or any(w in raw_lower for w in ("giảm giá", "khuyến mãi", "ưu đãi", "rẻ", "tiết kiệm")):
        sort_by = "price_asc"
    elif any(w in raw_lower for w in ("bán chạy", "hot nhất", "ngon nhất", "phổ biến", "bán chạy nhất")):
        sort_by = "best_seller"

    target_style = updated_state.food_style
    is_drink_query = any(
        w in raw_lower
        for w in (
            "nước uống", "đồ uống", "thức uống", "giải khát",
            "uống nước", "tìm nước", "gọi nước", "đặt nước", "uống gì", "nước gì",
        )
    )
    if is_drink_query:
        target_style = "DRINK"
        updated_state.food_style = "DRINK"
        updated_state.included_ingredients = []
        updated_state.spicy_level = None
        if updated_state.diet_type == "NON_VEGETARIAN":
            updated_state.diet_type = None
    elif any(w in raw_lower for w in ("món nước", "bún nước", "mì nước")):
        target_style = "SOUP"
        updated_state.food_style = "SOUP"

    search_keyword = None
    for kw, kw_pat in KEYWORD_SEARCH_PATTERNS:
        if re.search(kw_pat, raw_lower):
            search_keyword = kw
            break

    is_drink_keyword = search_keyword in ("trà", "cà phê")
    is_food_switch = any(
        w in raw_lower
        for w in ("món ăn", "đồ ăn", "thức ăn", "món chay", "món mặn", "món nào", "ăn gì")
    )
    if target_style == "DRINK" and not is_drink_query and not is_drink_keyword and (
        is_food_switch or (search_keyword is not None)
    ):
        target_style = None
        updated_state.food_style = None

    excluded_set = {e.lower() for e in updated_state.excluded_ingredients}
    target_ingredients = [
        ing for ing in updated_state.included_ingredients if ing.lower() not in excluded_set
    ]
    if "ingredient" in extracted_entities:
        cand_ing = extracted_entities["ingredient"]
        if (
            cand_ing.lower() not in excluded_set
            and cand_ing.lower() != extracted_entities.get("excluded_ingredient", "").lower()
            and cand_ing not in target_ingredients
        ):
            target_ingredients.append(cand_ing)

    for canonical_ing, pattern in INGREDIENT_KEYWORD_PATTERNS:
        if canonical_ing.lower() in excluded_set:
            continue
        m_inc = re.search(pattern, raw_lower)
        if m_inc:
            left_ctx = raw_lower[max(0, m_inc.start() - 25) : m_inc.start()]
            is_neg_ctx = bool(
                re.search(
                    r"\b(không có|không chứa|không ăn|không lấy|bỏ|tránh|kiêng|ghét|dị ứng|loại trừ|không)\s*$",
                    left_ctx,
                )
            )
            if not is_neg_ctx and canonical_ing not in target_ingredients:
                target_ingredients.append(canonical_ing)

    # Contradiction Detection (Semantic Consistency Validation Layer)
    if "spicy_conflict" in extracted_entities:
        updated_state.spicy_level = None
        sql_data["contradiction"] = (
            "SPICY",
            "Dạ yêu cầu của quý khách đang có thông tin mâu thuẫn giữa 'không cay' và 'cay/thật cay'. "
            "Anh/chị muốn tìm món hoàn toàn không cay hay món cay nồng để em lọc chính xác hơn ạ?",
        )
    elif "price_conflict" in extracted_entities:
        p1, p2 = extracted_entities["price_conflict"]
        updated_state.min_price = None
        updated_state.max_price = None
        sql_data["contradiction"] = (
            "PRICE",
            f"Dạ mức giá quý khách đưa ra đang mâu thuẫn nhau (vừa giới hạn {p1:,}đ vừa yêu cầu {p2:,}đ). "
            "Anh/chị muốn em tìm món theo mức giá hoặc khoảng ngân sách nào để tư vấn chính xác ạ?",
        )
    else:
        has_diet_in_turn = "diet_type" in extracted_entities or any(
            w in raw_lower for w in ("chay", "ăn chay", "đồ chay", "món chay", "thuần chay")
        )
        meat_conflicts = [
            ing for ing in target_ingredients
            if ing.lower() in MEAT_OR_SEAFOOD_SET and ing.lower() not in excluded_set
        ]
        if updated_state.diet_type in ("VEGETARIAN", "VEGAN") and meat_conflicts and has_diet_in_turn:
            updated_state.included_ingredients = []
            conflict_meat = ", ".join(meat_conflicts)
            if "phù hợp" in raw_lower or "ăn chay" in raw_lower:
                msg = (
                    f"Dạ các món chay thực thụ của quán không sử dụng nguyên liệu động vật như '{conflict_meat}' ạ. "
                    "Anh/chị muốn hỏi các món chay làm từ nấm/đậu hũ thanh đạm, hay anh/chị đang muốn tìm món mặn bình thường ạ?"
                )
            else:
                msg = (
                    f"Dạ yêu cầu 'món chay' và '{conflict_meat}' đang mâu thuẫn với nhau vì món chay của nhà hàng không chứa thịt động vật. "
                    "Anh/chị muốn em gợi ý món chay thanh đạm hay chuyển sang tìm các món từ thịt ạ?"
                )
            sql_data["contradiction"] = ("DIET", msg)

    food_in_msg = extracted_entities.get("food_name")
    if sql_data.get("contradiction"):
        updated_state.food_name = None
        return sql_data

    if food_in_msg and food_in_msg not in ("gà", "bò", "tôm", "cá", "heo"):
        matched = [f for f in all_foods if food_in_msg.lower() in f["name"].lower() or f["slug"] in food_in_msg.lower()]
        sql_data["foods"] = matched
        updated_state.food_name = matched[0]["name"] if matched else food_in_msg
        return sql_data

    updated_state.food_name = None
    has_filter_entities = any(
        k in extracted_entities
        for k in (
            "food_style", "diet_type", "spicy_level", "flavor",
            "max_price", "min_price", "excluded_ingredient",
            "excluded_ingredients", "excluded_allergens", "ingredient",
        )
    )
    has_any_active_filter = bool(
        target_style
        or updated_state.diet_type
        or updated_state.spicy_level
        or updated_state.max_price
        or updated_state.min_price
        or updated_state.excluded_ingredients
        or updated_state.excluded_allergens
        or target_ingredients
        or search_keyword
    )

    is_superlative_price = is_most_expensive or is_cheapest
    is_vague_cheap = (
        not is_cheapest
        and any(w in raw_lower for w in ("rẻ", "bình dân", "nhiều topping"))
        and not (updated_state.max_price or updated_state.min_price)
    )
    is_broad_ask = any(
        w in raw_lower
        for w in (
            "quán có gì ngon", "có món nào ngon", "món nào ngon", "món gì ngon",
            "nên ăn gì", "gợi ý", "tư vấn", "đặc biệt",
            "chưa biết ăn gì", "không biết ăn gì", "ăn gì giờ",
        )
    )
    is_undecided_consult = any(
        w in raw_lower
        for w in (
            "chưa biết ăn gì", "không biết ăn gì", "ăn gì giờ",
            "tư vấn giúp", "tư vấn cho", "gợi ý giúp",
        )
    )
    is_asking_alternative = any(
        w in raw_lower for w in ("món khác", "đổi món", "món nào khác", "còn món nào khác")
    )
    is_casual_craving = any(
        w in raw_lower
        for w in (
            "đói quá", "đói bụng", "trưa nay ăn gì", "tối nay ăn gì", "sáng nay ăn gì",
            "chiều nay ăn gì", "hôm nay ăn gì", "ăn gì bây giờ",
            "nhẹ bụng", "đỡ ngán", "có gì mát", "mát mát", "giải nhiệt",
            "ăn nhẹ", "ăn vặt", "lót dạ", "ăn no", "chắc bụng", "trời lạnh", "ấm bụng",
        )
    )

    # Detect user's dining goal / occasion to narrow recommendations conversationally
    if any(w in raw_lower for w in ("trời lạnh", "ấm bụng")):
        updated_state.occasion_goal = "WARM_SOUP"
    elif any(w in raw_lower for w in ("ăn nhẹ", "ăn vặt", "lót dạ", "nhẹ bụng")):
        updated_state.occasion_goal = "LIGHT_SNACK"
    elif any(w in raw_lower for w in ("ăn no", "chắc bụng", "đói quá", "đói bụng")):
        updated_state.occasion_goal = "HEARTY_MEAL"
    elif any(w in raw_lower for w in ("có gì mát", "mát mát", "giải nhiệt")):
        updated_state.occasion_goal = "COOL_REFRESH"

    is_explicit_popular = is_superlative_price or is_casual_craving or is_asking_alternative or any(
        w in raw_lower for w in ("bán chạy", "hot nhất", "phổ biến", "ngon nhất")
    )
    is_bare_non_spicy = (
        updated_state.spicy_level == "NONE"
        and not target_style
        and not updated_state.diet_type
        and not updated_state.max_price
        and not updated_state.min_price
        and not target_ingredients
        and not updated_state.excluded_ingredients
        and not updated_state.excluded_allergens
        and not search_keyword
        and "nào không cay" in raw_lower
    )

    if is_vague_cheap and not search_keyword and not target_style and not updated_state.diet_type:
        if "topping" in raw_lower:
            sql_data["clarification"] = (
                "Dạ tiêu chí 'rẻ' và 'nhiều topping' còn tùy thuộc vào mức ngân sách và loại món anh/chị thích ạ. "
                "Anh/chị muốn tìm món tầm giá bao nhiêu (ví dụ dưới 45k) và thích phở, bún hay cơm ạ?"
            )
        else:
            sql_data["clarification"] = (
                "Dạ anh/chị muốn tìm món giá rẻ trong tầm khoảng bao nhiêu ạ "
                "(ví dụ: dưới 30.000đ, dưới 40.000đ hay dưới 50.000đ), và thích món nước hay món khô ạ?"
            )
        return sql_data

    if is_bare_non_spicy:
        sql_data["clarification"] = (
            "Dạ quán có nhiều món không cay ở cả nhóm món nước, món khô và đồ chay ạ. "
            "Anh/chị muốn tìm món nước (phở/bún), món khô (cơm/bánh mì) hay món chay không cay ạ?"
        )
        return sql_data

    if is_undecided_consult and not has_any_active_filter and not is_casual_craving and not is_asking_alternative:
        sql_data["clarification"] = (
            "Dạ để em tìm đúng món hợp ý nhất, anh/chị cho em hỏi nhanh nhé:\n"
            "1. Mình ăn **một mình** hay **đi nhóm**?\n"
            "2. Mình đang muốn **món nước nóng hổi** (phở/bún), **cơm chắc bụng**, **món chay**, hay **đồ uống giải khát** ạ?"
        )
        return sql_data

    if is_broad_ask and not has_any_active_filter and not is_explicit_popular:
        sql_data["clarification"] = (
            "Dạ quán phục vụ đa dạng các món Việt đặc trưng ạ. "
            "Anh/chị đang muốn tìm món nước, món khô, món chay hay đồ ăn vặt / thức uống để em gợi ý đúng gu nhé?"
        )
        return sql_data

    unknown_dish_candidate = None
    if not has_filter_entities and not search_keyword and not is_drink_query and not is_broad_ask and not is_explicit_popular:
        m_unk = re.search(
            r"(?:quán|nhà hàng|tiệm|bên mình|ở đây)?\s*(?:có\s+bán|có\s+phục\s+vụ|bán|có|phục\s+vụ|làm|tìm|muốn\s+ăn|thèm)\s+(?:các\s+)?(?:món\s+ăn\s+|món\s+)?([a-zA-Z0-9_\s\u00C0-\u024F\u1EA0-\u1EF9]+?)(?:\s+(?:không|ko|k|chưa|vậy|ạ|nhé|đâu)(?=\s|$|[?.!,])|\s*\?*$)",
            raw_lower,
        )
        if m_unk:
            cand = m_unk.group(1).strip(" ?.!,").strip()
            cand = re.sub(r"^(?:bán|phục vụ|làm|món ăn|món)\s+", "", cand).strip()
            generic_ignores = {
                "gì", "gì đó", "món gì", "món nào", "nào", "đồ ăn", "thức ăn", "món ăn",
                "gì ngon", "nào ngon", "nào rẻ", "món mới", "món đặc biệt", "không", "được", "được không",
                "trưa", "sáng", "tối", "chiều", "nhanh", "no", "nhẹ bụng", "gì nhẹ bụng", "đỡ ngán",
            }
            if cand and cand not in generic_ignores and len(cand) >= 2:
                cand_matches = [
                    f for f in all_foods
                    if cand in f["name"].lower()
                    or cand in f.get("category_name", "").lower()
                    or any(cand in ing.lower() for ing in f.get("ingredients", []))
                ]
                if not cand_matches:
                    unknown_dish_candidate = cand
                elif not search_keyword:
                    search_keyword = cand

    if unknown_dish_candidate:
        sql_data["not_found_food"] = unknown_dish_candidate
        return sql_data

    include_drinks_flag = target_style == "DRINK" or search_keyword in ("trà", "cà phê")
    goal_temperature = None
    goal_meal_time = None
    goal_categories = None
    goal = updated_state.occasion_goal
    if not target_style and not search_keyword:
        if goal == "WARM_SOUP":
            target_style = "SOUP"
            goal_temperature = "HOT"
        elif goal == "LIGHT_SNACK":
            goal_meal_time = "Ăn nhẹ"
        elif goal == "HEARTY_MEAL":
            goal_categories = ["com-viet-truyen-thong", "pho-bun-nuoc", "mon-kho-tron-banh-mi"]
        elif goal == "COOL_REFRESH":
            goal_temperature = "COLD"
            include_drinks_flag = True

    exclude_ids = list(updated_state.last_suggested_food_ids) if is_asking_alternative else None

    matched = RecommendationEngine.recommend_single(
        all_foods,
        food_style=target_style,
        diet_type=updated_state.diet_type,
        spicy_level=updated_state.spicy_level,
        flavor=updated_state.flavor,
        temperature=goal_temperature,
        meal_time=goal_meal_time,
        max_price=updated_state.max_price,
        min_price=updated_state.min_price,
        excluded_ingredients=updated_state.excluded_ingredients,
        excluded_allergens=updated_state.excluded_allergens,
        included_ingredients=target_ingredients if target_ingredients else None,
        keyword=search_keyword,
        category_slugs=goal_categories,
        exclude_food_ids=exclude_ids,
        include_drinks=include_drinks_flag,
        top_k=5,
        sort_by=sort_by,
    )
    if not matched and exclude_ids:
        updated_state.last_suggested_food_ids = []
        matched = RecommendationEngine.recommend_single(
            all_foods,
            food_style=target_style,
            diet_type=updated_state.diet_type,
            spicy_level=updated_state.spicy_level,
            flavor=updated_state.flavor,
            temperature=goal_temperature,
            meal_time=goal_meal_time,
            max_price=updated_state.max_price,
            min_price=updated_state.min_price,
            excluded_ingredients=updated_state.excluded_ingredients,
            excluded_allergens=updated_state.excluded_allergens,
            included_ingredients=target_ingredients if target_ingredients else None,
            keyword=search_keyword,
            category_slugs=goal_categories,
            include_drinks=include_drinks_flag,
            top_k=5,
            sort_by=sort_by,
        )
    if (
        not matched
        and (updated_state.min_price or updated_state.max_price)
        and "max_price" not in extracted_entities
        and "min_price" not in extracted_entities
    ):
        updated_state.min_price = None
        updated_state.max_price = None
        matched = RecommendationEngine.recommend_single(
            all_foods,
            food_style=target_style,
            diet_type=updated_state.diet_type,
            spicy_level=updated_state.spicy_level,
            flavor=updated_state.flavor,
            excluded_ingredients=updated_state.excluded_ingredients,
            excluded_allergens=updated_state.excluded_allergens,
            included_ingredients=target_ingredients if target_ingredients else None,
            keyword=search_keyword,
            include_drinks=include_drinks_flag,
            top_k=5,
            sort_by=sort_by,
        )
    if not matched and not has_filter_entities and not search_keyword:
        if updated_state.excluded_ingredients or updated_state.excluded_allergens or updated_state.diet_type:
            matched = RecommendationEngine.recommend_single(
                all_foods,
                food_style=target_style,
                diet_type=updated_state.diet_type,
                excluded_ingredients=updated_state.excluded_ingredients,
                excluded_allergens=updated_state.excluded_allergens,
                include_drinks=include_drinks_flag,
                top_k=4,
                sort_by="rating",
            )
        else:
            matched = RecommendationEngine.recommend_single(
                all_foods,
                food_style=target_style,
                include_drinks=include_drinks_flag,
                top_k=4,
                sort_by="rating",
            )

    sql_data["foods"] = matched
    sql_data["is_drink_query"] = (target_style == "DRINK")
    sql_data["search_type"] = "price_asc_superlative" if is_cheapest else sort_by
    if matched:
        updated_state.last_suggested_food_ids = [f["id"] for f in matched[:4]]
        updated_state.last_suggested_food_names = [f["name"] for f in matched[:4]]
        if is_asking_alternative:
            sql_data["custom_intro"] = "Dạ em đổi sang vài lựa chọn khác để anh/chị tham khảo thêm ạ:"
        elif goal == "WARM_SOUP":
            sql_data["custom_intro"] = "Dạ trời mát/lạnh dùng mấy món nước nóng hổi này rất ấm bụng ạ:"
        elif goal == "LIGHT_SNACK":
            sql_data["custom_intro"] = "Dạ nếu muốn ăn nhẹ bụng, anh/chị tham khảo các món này nhé:"
        elif goal == "COOL_REFRESH":
            sql_data["custom_intro"] = "Dạ các món thanh mát giải nhiệt đang sẵn sàng phục vụ gồm:"

        # Progressive conversational narrowing follow-up
        if target_style != "DRINK":
            if not updated_state.spicy_level and len(matched) > 1:
                sql_data["followup_question"] = (
                    "Anh/chị thích ăn **không cay** hay **cay nhẹ**? Hoặc cần lọc thêm mức giá (ví dụ dưới 50k) để em chốt giúp ạ?"
                )
            elif not updated_state.max_price and len(matched) > 1:
                sql_data["followup_question"] = (
                    "Quý khách muốn giới hạn ngân sách tầm bao nhiêu không, hay chọn món đầu tiên để em thêm vào giỏ luôn ạ?"
                )
            else:
                sql_data["followup_question"] = (
                    f"Anh/chị muốn thêm món nào vào giỏ (ví dụ nhắn 'thêm món đầu'), xem món khác, hay tìm thêm đồ uống kèm theo ạ?"
                )
    return sql_data


def evaluate_food_attribute_query(
    raw_message: str,
    detected_intent: str,
    extracted_entities: Dict[str, Any],
    updated_state: DialogueState,
    all_foods: List[Dict[str, Any]],
) -> Tuple[str, Dict[str, Any]]:
    """Handles ASK_PRICE, ASK_INGREDIENTS, ASK_AVAILABILITY, ASK_SPICY_LEVEL, ASK_ALLERGENS, ASK_DESCRIPTION."""
    sql_data: Dict[str, Any] = {"foods": []}
    raw_lower_attr = raw_message.lower()

    if any(
        w in raw_lower_attr
        for w in ("dùng chung dầu", "dầu chiên", "chế biến chung", "bếp chung", "dụng cụ chung", "lây nhiễm chéo", "nhiễm chéo")
    ):
        sql_data["unverified_kitchen_safety"] = True
        return detected_intent, sql_data

    target_food_name = extracted_entities.get("food_name") or updated_state.food_name
    is_unresolved_anaphora = (
        not target_food_name
        and bool(re.search(r"\b(?:món này|món đó|món kia|món vừa rồi|món ấy)\b", raw_lower_attr))
    )
    if is_unresolved_anaphora:
        sql_data["missing_food_reference"] = True
        return detected_intent, sql_data

    if not target_food_name:
        m = re.search(
            r"(?:giá\s+(?:món|của\s+món)?|món|về\s+món|giới\s+thiệu\s+món)\s+([a-zA-Z0-9_\s\u00C0-\u024F\u1EA0-\u1EF9]+?)(?:\s+(?:giá|bao nhiêu|có|còn|hết|chứa|làm|đi)|\s*$|\?)",
            raw_message,
            re.IGNORECASE,
        )
        if m:
            cand_attr = m.group(1).strip()
            if cand_attr.lower() not in ("này", "đó", "kia", "ấy", "gì", "nào"):
                target_food_name = cand_attr

    if target_food_name:
        matched = [f for f in all_foods if target_food_name.lower() in f["name"].lower() or f["slug"] in target_food_name.lower()]
        sql_data["foods"] = matched
        if matched:
            updated_state.food_name = matched[0]["name"]

    if detected_intent == "ASK_SPICY_LEVEL" and not sql_data["foods"] and not is_unresolved_anaphora:
        spicy_target = updated_state.spicy_level or "HOT"
        spicy_matched = [f for f in all_foods if f.get("spicy_level") == spicy_target]
        if spicy_matched:
            sql_data["foods"] = spicy_matched[:4]
            detected_intent = "FIND_FOOD"

    return detected_intent, sql_data


def evaluate_combo_query(
    raw_message: str,
    updated_state: DialogueState,
    all_foods: List[Dict[str, Any]],
) -> Dict[str, Any]:
    sql_data: Dict[str, Any] = {"foods": []}
    clean_text = re.sub(r"[^\w\s]", " ", raw_message.lower())
    p_m = re.search(r"\b(?:cho|đi|nhóm|hợp\s+với|dành\s+cho|với)\s+(\d+)\s+người\b", clean_text)
    p_count = int(p_m.group(1)) if p_m else (updated_state.person_count or 2)
    budget = max(updated_state.max_price or 0, 80000 * p_count)
    combo = RecommendationEngine.recommend_combo(
        all_foods,
        budget=budget,
        person_count=p_count,
        food_style=updated_state.food_style,
        diet_type=updated_state.diet_type,
        spicy_level=updated_state.spicy_level,
        excluded_ingredients=updated_state.excluded_ingredients,
    )
    sql_data["combo"] = combo
    if combo:
        sql_data["foods"] = [item["food"] for item in combo["items"]]
    return sql_data


def build_suggested_quick_replies(
    intent: str,
    updated_state: DialogueState,
    sql_data: Dict[str, Any],
) -> List[str]:
    """Generates dynamic next-turn discovery & action chips aligned with current dialogue context."""
    foods = sql_data.get("foods", [])
    if sql_data.get("clarification") or intent in ("GREETING", "ASK_FOOD_CATEGORY"):
        return [
            "Món nước nóng hổi",
            "Cơm / món khô chắc bụng",
            "Món chay thanh đạm",
            "Đi nhóm 3 người tầm 200k",
            "Đồ uống giải khát",
        ]

    if intent in ("FIND_FOOD", "RECOMMEND_FOOD") and foods:
        replies: List[str] = []
        if updated_state.food_style == "DRINK":
            replies.extend(["Đồ uống dưới 30k", "Có đồ uống nào không sữa không?", "Tìm món ăn no"])
        else:
            if not updated_state.spicy_level:
                replies.append("Không cay nhé")
            if not updated_state.max_price:
                replies.append("Dưới 50k thôi")
            replies.append("Đổi món khác")
            replies.append("Thêm món đầu")
            if len(replies) < 4:
                replies.append("Tìm thêm nước uống")
        return replies[:4]

    if intent == "ADD_TO_CART":
        return ["Tìm thêm nước uống", "Xem giỏ hàng", "Chốt đơn", "Đổi món khác"]

    return ["Chưa biết ăn gì, tư vấn giúp", "Món nước không cay", "Món chay thanh đạm", "Đồ uống dưới 35k"]
