"""Chatbot Orchestrator Service integrating NLP modules with SQL repository and RAG."""
import json
import re
import time
import uuid
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from backend.app.models.entities import (
    Conversation, Message, RagDocument, ChatbotAnalytics, User, Order
)
from backend.app.repositories.food_repo import FoodRepository
from backend.app.services.order_service import CartService, OrderService
from nlp.intent_classification.classifier import IntentClassifier, MultiIntentClassifier
from nlp.entity_extraction.hybrid_extractor import HybridEntityExtractor
from nlp.dialogue_manager.dialogue_state import DialogueState, DialogueStateManager
from nlp.recommendation.recommender import RecommendationEngine
from nlp.rag.rag_pipeline import CulinaryRAGPipeline
from backend.app.core.config import settings


class ChatbotService:
    def __init__(self):
        # Load trained intent model
        model_path = "models/intent_baseline_svm.joblib"
        self.intent_classifier = IntentClassifier(model_type="baseline_svm", model_path=model_path)
        self.multi_intent = MultiIntentClassifier(self.intent_classifier)
        self.entity_extractor = HybridEntityExtractor()

    def process_message(
        self,
        db: Session,
        raw_message: str,
        conversation_uid: Optional[str] = None,
        user: Optional[User] = None,
        session_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        start_time = time.time()
        session_key = session_key or conversation_uid

        # 1. Get or create conversation record
        conv = None
        if conversation_uid:
            conv = db.query(Conversation).filter(Conversation.conversation_uid == conversation_uid).first()
        if not conv:
            conversation_uid = conversation_uid or f"conv_{uuid.uuid4().hex[:12]}"
            conv = Conversation(
                conversation_uid=conversation_uid,
                user_id=user.id if user else None,
                dialogue_state_json="{}",
                ai_mode_used=settings.active_ai_mode,
            )
            db.add(conv)
            db.commit()
            db.refresh(conv)

        # 2. Parse current dialogue state
        state_dict = json.loads(conv.dialogue_state_json or "{}")
        current_state = DialogueState.from_dict(state_dict)
        was_pending_confirmation = current_state.pending_order_confirmation

        # 3. NLP Pipeline: Intent Classification + Slot Extraction
        detected_intent = self.intent_classifier.predict(raw_message)
        extracted_entities = self.entity_extractor.extract(raw_message)

        # 4. DST: Update dialogue state with accumulation & negation rules
        updated_state = DialogueStateManager.update_state(
            current_state, detected_intent, extracted_entities, raw_message
        )
        conv.dialogue_state_json = json.dumps(updated_state.to_dict(), ensure_ascii=False)

        # 5. SQL Database Grounding: Fetch foods, cart, and documents
        all_foods = FoodRepository.get_all_foods(db)
        cart = CartService.get_or_create_cart(db, user.id if user else None, session_key)

        sql_data: Dict[str, Any] = {"foods": [], "cart_items": [], "total_amount": 0}

        # Cart management intents
        if detected_intent == "ADD_TO_CART":
            raw_lower_add = raw_message.lower()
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
                and any(w in raw_lower_add for w in ("món đó", "món này", "món vừa rồi", "nó"))
            ):
                items_to_add = [{"food_name": updated_state.food_name, "quantity": updated_state.quantity}]

            added_names = []
            unavailable_names = []

            if items_to_add:
                for item in items_to_add:
                    f_match = next(
                        (f for f in all_foods if item["food_name"].lower() in f["name"].lower()),
                        None,
                    )
                    if f_match:
                        if f_match.get("is_available", True):
                            CartService.add_item(db, cart, f_match["id"], item.get("quantity", 1))
                            added_names.append({"name": f_match["name"], "quantity": item.get("quantity", 1)})
                        else:
                            unavailable_names.append(f_match["name"])
            else:
                # Check if user specified a generic dish category (e.g. "thêm bún vào giỏ hàng", "đặt phở")
                generic_keywords = [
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
                matched_kw = None
                for kw in generic_keywords:
                    if re.search(rf"\b{re.escape(kw)}\b", raw_lower_add):
                        matched_kw = kw
                        break

                if matched_kw:
                    candidates = [
                        f
                        for f in all_foods
                        if f.get("is_available", True)
                        and re.search(rf"\b{re.escape(matched_kw)}\b", f["name"].lower())
                    ]
                    if len(candidates) == 1:
                        only_food = candidates[0]
                        qty = extracted_entities.get("quantity", 1)
                        CartService.add_item(db, cart, only_food["id"], qty)
                        added_names.append({"name": only_food["name"], "quantity": qty})
                    elif len(candidates) > 1:
                        sql_data["foods"] = candidates
                        sql_data["show_all_candidates"] = True
                        sql_data["ambiguous_add_keyword"] = matched_kw
                        sql_data["add_to_cart_status"] = "MULTIPLE_MATCHES"

            if added_names:
                sql_data["add_to_cart_status"] = "ADDED"
                sql_data["added_items"] = added_names
            elif unavailable_names and not sql_data.get("add_to_cart_status"):
                sql_data["add_to_cart_status"] = "OUT_OF_STOCK"
                sql_data["unavailable_food_name"] = unavailable_names[0]
            elif not sql_data.get("add_to_cart_status"):
                sql_data["add_to_cart_status"] = "NOT_FOUND"
                sql_data["foods"] = RecommendationEngine.recommend_single(all_foods, top_k=4, sort_by="rating")

            cart_resp = CartService.get_cart_response(db, cart)
            sql_data["cart_items"] = added_names if added_names else cart_resp["items"]
            sql_data["total_amount"] = cart_resp["total_amount"]

        elif detected_intent == "REMOVE_FROM_CART":
            target_del = extracted_entities.get("food_name") or updated_state.food_name
            if not target_del:
                m_del = re.search(r"\b(?:hủy|huỷ|bỏ|xóa|xoá|bớt|trừ)\s+(?:món\s+|phần\s+|tô\s+|suất\s+|đĩa\s+|ly\s+)?([a-zA-Z0-9_\s\u00C0-\u024F\u1EA0-\u1EF9]+)", raw_message, re.IGNORECASE)
                if m_del:
                    target_del = m_del.group(1).strip()

            if target_del:
                # Strip trailing price/hyphens like "- 40,000đ"
                target_del = re.sub(r"[-–—]?\s*\d+(?:[.,]\d+)?\s*(?:k|đ|đồng|vnd)?\s*$", "", target_del, flags=re.IGNORECASE).strip()
                f_match = next((f for f in all_foods if target_del.lower() in f["name"].lower() or f["slug"] in target_del.lower() or f["name"].lower() in target_del.lower()), None)
                if f_match:
                    CartService.remove_item(db, cart, f_match["id"], updated_state.quantity or 1)
                    sql_data["removed_food_name"] = f_match["name"]

            cart_resp = CartService.get_cart_response(db, cart)
            sql_data["cart_items"] = cart_resp["items"]
            sql_data["total_amount"] = cart_resp["total_amount"]

        elif detected_intent == "VIEW_CART":
            cart_resp = CartService.get_cart_response(db, cart)
            sql_data["cart_items"] = cart_resp["items"]
            sql_data["total_amount"] = cart_resp["total_amount"]

        elif detected_intent == "CREATE_ORDER":
            cart_resp = CartService.get_cart_response(db, cart)
            sql_data["cart_items"] = cart_resp["items"]
            sql_data["total_amount"] = cart_resp["total_amount"]
            raw_lower_order = raw_message.lower()
            is_confirming = was_pending_confirmation and any(
                w in raw_lower_order for w in ("xác nhận", "đồng ý", "hoàn tất", "chắc chắn")
            )
            if is_confirming and cart.items:
                recipient_name = (user.full_name if user else None) or "Khách hàng SmartFood"
                recipient_phone = (user.phone if user and user.phone else None) or "0900000000"
                delivery_address = (user.address if user and user.address else None) or "Giao tận nơi / Nhận tại quán"
                order = OrderService.create_order_from_cart(
                    db,
                    cart,
                    recipient_name=recipient_name,
                    recipient_phone=recipient_phone,
                    delivery_address=delivery_address,
                    payment_method="COD",
                    conversation_uid=conversation_uid,
                )
                updated_state.pending_order_confirmation = False
                conv.dialogue_state_json = json.dumps(updated_state.to_dict(), ensure_ascii=False)
                sql_data["created_order"] = {
                    "order_code": order.order_code,
                    "total_amount": order.total_amount,
                    "status": order.status,
                }
                sql_data["total_amount"] = order.total_amount

        elif detected_intent == "TRACK_ORDER":
            order_q = db.query(Order)
            if user:
                order_q = order_q.filter(Order.user_id == user.id)
            else:
                order_q = order_q.filter(Order.conversation_uid == conversation_uid)
            orders = order_q.order_by(Order.created_at.desc()).limit(5).all()
            sql_data["orders"] = [
                {
                    "order_code": o.order_code,
                    "status": o.status,
                    "total_amount": o.total_amount,
                }
                for o in orders
            ]

        # Menu viewing intent
        elif detected_intent == "ASK_FOOD_CATEGORY":
            sql_data["foods"] = all_foods[:8]

        # Multi-condition Food Search / Recommendation intents
        elif detected_intent in ("FIND_FOOD", "RECOMMEND_FOOD"):
            raw_lower = raw_message.lower()
            sort_by = "rating"
            if any(w in raw_lower for w in ("bán chạy", "hot nhất", "ngon nhất", "phổ biến", "bán chạy nhất")):
                sort_by = "best_seller"
            elif any(w in raw_lower for w in ("giảm giá", "khuyến mãi", "ưu đãi", "rẻ", "tiết kiệm")):
                sort_by = "price_asc"

            # Determine food style or drink intent
            target_style = updated_state.food_style
            is_drink_query = any(
                w in raw_lower
                for w in ("nước uống", "đồ uống", "thức uống", "giải khát", "uống nước", "tìm nước")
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

            # Keyword search (dish families, tea, coffee, desserts, bread, etc.)
            search_keyword = None
            keyword_patterns = [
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
            for kw, kw_pat in keyword_patterns:
                if re.search(kw_pat, raw_lower):
                    search_keyword = kw
                    break

            # If user switched from DRINK to a specific food category, clear stale DRINK filter
            if search_keyword and search_keyword not in ("trà", "cà phê") and target_style == "DRINK":
                target_style = None
                updated_state.food_style = None

            # Ingredient search (never include negated/excluded ingredients)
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

            ingredient_keywords = [
                ("thịt gà", r"\b(?:liên quan đến gà|liên quan tới gà|món gà|thịt gà|về gà|gà)\b"),
                ("thịt bò", r"\b(?:liên quan đến bò|liên quan tới bò|món bò|thịt bò|về bò|bò)\b"),
                ("tôm tươi", r"\b(?:liên quan đến tôm|món tôm|tôm tươi|tôm)\b"),
                ("cá", r"\b(?:liên quan đến cá|món cá|cá lóc|chả cá)\b"),
            ]
            for canonical_ing, pattern in ingredient_keywords:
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

            food_in_msg = extracted_entities.get("food_name")
            if food_in_msg and food_in_msg not in ("gà", "bò", "tôm", "cá", "heo"):
                matched = [f for f in all_foods if food_in_msg.lower() in f["name"].lower() or f["slug"] in food_in_msg.lower()]
                sql_data["foods"] = matched
                updated_state.food_name = matched[0]["name"] if matched else food_in_msg
            else:
                updated_state.food_name = None
                matched = RecommendationEngine.recommend_single(
                    all_foods,
                    food_style=target_style,
                    diet_type=updated_state.diet_type,
                    spicy_level=updated_state.spicy_level,
                    max_price=updated_state.max_price,
                    min_price=updated_state.min_price,
                    excluded_ingredients=updated_state.excluded_ingredients,
                    included_ingredients=target_ingredients if target_ingredients else None,
                    keyword=search_keyword,
                    top_k=5,
                    sort_by=sort_by
                )
                if not matched and (updated_state.min_price or updated_state.max_price):
                    # Gracefully relax stale price constraints to prevent dead-end in multi-turn
                    updated_state.min_price = None
                    updated_state.max_price = None
                    matched = RecommendationEngine.recommend_single(
                        all_foods,
                        food_style=target_style,
                        diet_type=updated_state.diet_type,
                        spicy_level=updated_state.spicy_level,
                        excluded_ingredients=updated_state.excluded_ingredients,
                        included_ingredients=target_ingredients if target_ingredients else None,
                        keyword=search_keyword,
                        top_k=5,
                        sort_by=sort_by
                    )
                if not matched and (updated_state.excluded_ingredients or updated_state.diet_type):
                    # Relax style/spicy/included constraints while strictly preserving safety/diet exclusions
                    matched = RecommendationEngine.recommend_single(
                        all_foods,
                        diet_type=updated_state.diet_type,
                        excluded_ingredients=updated_state.excluded_ingredients,
                        top_k=4,
                        sort_by="rating",
                    )
                elif not matched:
                    # Final fallback: recommend top-rated dishes
                    matched = RecommendationEngine.recommend_single(
                        all_foods,
                        top_k=4,
                        sort_by="rating"
                    )
                sql_data["foods"] = matched
                sql_data["search_type"] = sort_by

        # Specific food attribute queries
        elif detected_intent in ("ASK_PRICE", "ASK_INGREDIENTS", "ASK_AVAILABILITY", "ASK_SPICY_LEVEL", "ASK_ALLERGENS", "ASK_DESCRIPTION"):
            target_food_name = extracted_entities.get("food_name") or updated_state.food_name
            if not target_food_name:
                m = re.search(
                    r"(?:giá\s+(?:món|của\s+món)?|món|về\s+món|giới\s+thiệu\s+món)\s+([a-zA-Z0-9_\s\u00C0-\u024F\u1EA0-\u1EF9]+?)(?:\s+(?:giá|bao nhiêu|có|còn|hết|chứa|làm|đi)|\s*$|\?)",
                    raw_message,
                    re.IGNORECASE,
                )
                if m:
                    target_food_name = m.group(1).strip()

            if target_food_name:
                matched = [f for f in all_foods if target_food_name.lower() in f["name"].lower() or f["slug"] in target_food_name.lower()]
                sql_data["foods"] = matched
                if matched:
                    updated_state.food_name = matched[0]["name"]
            else:
                sql_data["foods"] = []

            # If spice level query has no specific food, suggest foods matching that spice level
            if detected_intent == "ASK_SPICY_LEVEL" and not sql_data["foods"]:
                spicy_target = updated_state.spicy_level or "HOT"
                spicy_matched = [f for f in all_foods if f.get("spicy_level") == spicy_target]
                if spicy_matched:
                    sql_data["foods"] = spicy_matched[:4]
                    detected_intent = "FIND_FOOD"

        elif detected_intent == "RECOMMEND_COMBO":
            clean_text = re.sub(r"[^\w\s]", " ", raw_message.lower())
            p_m = re.search(r"\b(?:cho|đi|nhóm|hợp\s+với|dành\s+cho|với)\s+(\d+)\s+người\b", clean_text)
            p_count = int(p_m.group(1)) if p_m else (updated_state.person_count or 2)
            # Budget must scale with person count
            budget = max(updated_state.max_price or 0, 80000 * p_count)
            combo = RecommendationEngine.recommend_combo(
                all_foods,
                budget=budget,
                person_count=p_count,
                food_style=updated_state.food_style,
                diet_type=updated_state.diet_type,
                spicy_level=updated_state.spicy_level,
                excluded_ingredients=updated_state.excluded_ingredients
            )
            sql_data["combo"] = combo
            if combo:
                sql_data["foods"] = [item["food"] for item in combo["items"]]

        # Persist any state adjustments made during SQL retrieval / relaxation
        conv.dialogue_state_json = json.dumps(updated_state.to_dict(), ensure_ascii=False)

        # 6. RAG Document Retrieval
        raw_rag_docs = db.query(RagDocument).filter(RagDocument.is_approved.is_(True)).all()
        rag_corpus = [{"title": d.title, "content": d.content, "category": d.category} for d in raw_rag_docs]
        rag_pipeline = CulinaryRAGPipeline(rag_corpus)
        retrieved_docs = rag_pipeline.retrieve_documents(raw_message, top_k=2)

        # 7. Generate Response (Dual Mode)
        mode = settings.active_ai_mode
        nlg_result = rag_pipeline.generate_response(
            raw_message, detected_intent, extracted_entities, sql_data, retrieved_docs, ai_mode=mode
        )

        latency_ms = round((time.time() - start_time) * 1000, 2)

        # 8. Save user and assistant messages to database
        user_msg = Message(
            conversation_id=conv.id,
            sender_role="USER",
            content=raw_message,
            detected_intent=detected_intent,
            detected_entities_json=json.dumps(extracted_entities, ensure_ascii=False),
        )
        db.add(user_msg)

        ref_food_ids = [f["id"] for f in sql_data.get("foods", [])]
        bot_msg = Message(
            conversation_id=conv.id,
            sender_role="ASSISTANT",
            content=nlg_result["text"],
            detected_intent=detected_intent,
            referenced_food_ids_json=json.dumps(ref_food_ids),
            rag_sources_json=json.dumps(nlg_result["sources"], ensure_ascii=False),
            latency_ms=latency_ms
        )
        db.add(bot_msg)

        # Record analytics
        analytics = ChatbotAnalytics(
            conversation_id=conv.id,
            intent=detected_intent,
            entities_json=json.dumps(extracted_entities, ensure_ascii=False),
            matched_food_ids_json=json.dumps(ref_food_ids),
            has_grounded_evidence=bool(sql_data.get("foods") or retrieved_docs or sql_data.get("cart_items")),
            response_time_ms=latency_ms,
            ai_mode=nlg_result["mode"]
        )
        db.add(analytics)
        db.commit()

        # 9. Quick Replies
        quick_replies = ["Món nước dưới 60k", "Tìm món không cay", "Gợi ý combo 3 người 200k", "Xem giỏ hàng"]

        cart_resp = CartService.get_cart_response(db, cart)

        return {
            "conversation_uid": conversation_uid,
            "sender_role": "ASSISTANT",
            "message": nlg_result["text"],
            "detected_intent": detected_intent,
            "detected_entities": extracted_entities,
            "referenced_foods": (
                sql_data.get("foods", [])
                if sql_data.get("show_all_candidates")
                else sql_data.get("foods", [])[:4]
            ),
            "suggested_quick_replies": quick_replies,
            "ai_mode": nlg_result["mode"],
            "latency_ms": latency_ms,
            "cart_summary": cart_resp
        }

