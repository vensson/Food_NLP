"""Chatbot Orchestrator Service integrating NLP modules with SQL repository and RAG."""
import json
import re
import time
import uuid
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from backend.app.models.entities import (
    Conversation, Message, RagDocument, ChatbotAnalytics, User
)
from backend.app.repositories.food_repo import FoodRepository
from backend.app.services.order_service import CartService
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
            items_to_add = extracted_entities.get("food_items", [])
            if not items_to_add and updated_state.food_name:
                items_to_add = [{"food_name": updated_state.food_name, "quantity": updated_state.quantity}]

            added_names = []
            for item in items_to_add:
                f_match = next((f for f in all_foods if item["food_name"].lower() in f["name"].lower()), None)
                if f_match and f_match.get("is_available", True):
                    CartService.add_item(db, cart, f_match["id"], item.get("quantity", 1))
                    added_names.append({"name": f_match["name"], "quantity": item.get("quantity", 1)})

            cart_resp = CartService.get_cart_response(db, cart)
            sql_data["cart_items"] = added_names or cart_resp["items"]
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

        elif detected_intent in ("VIEW_CART", "CREATE_ORDER"):
            cart_resp = CartService.get_cart_response(db, cart)
            sql_data["cart_items"] = cart_resp["items"]
            sql_data["total_amount"] = cart_resp["total_amount"]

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
            if any(w in raw_lower for w in ("nước uống", "đồ uống", "thức uống", "giải khát")):
                target_style = "DRINK"
            elif any(w in raw_lower for w in ("món nước", "hủ tiếu", "phở", "bún nước", "mì nước")):
                target_style = "SOUP"

            # Keyword search (tea, coffee, desserts, bread, etc.)
            search_keyword = None
            if any(w in raw_lower for w in ("các loại trà", "loại trà", "về trà", "trà")):
                search_keyword = "trà"
            elif any(w in raw_lower for w in ("cà phê", "cafe")):
                search_keyword = "cà phê"
            elif any(w in raw_lower for w in ("chè",)):
                search_keyword = "chè"
            elif any(w in raw_lower for w in ("bánh mì", "bánh mỳ")):
                search_keyword = "bánh mì"

            # Ingredient search
            target_ingredients = list(updated_state.included_ingredients)
            if "ingredient" in extracted_entities and extracted_entities["ingredient"] not in target_ingredients:
                target_ingredients.append(extracted_entities["ingredient"])
            if any(w in raw_lower for w in ("liên quan đến gà", "liên quan tới gà", "món gà", "thịt gà", "về gà", "gà")) and "thịt gà" not in target_ingredients:
                target_ingredients.append("thịt gà")
            if any(w in raw_lower for w in ("liên quan đến bò", "liên quan tới bò", "món bò", "thịt bò", "về bò", "bò")) and "thịt bò" not in target_ingredients:
                target_ingredients.append("thịt bò")
            if any(w in raw_lower for w in ("liên quan đến tôm", "món tôm", "tôm tươi", "tôm")) and "tôm tươi" not in target_ingredients:
                target_ingredients.append("tôm tươi")
            if any(w in raw_lower for w in ("liên quan đến cá", "món cá", "cá lóc", "chả cá")) and "cá" not in target_ingredients:
                target_ingredients.append("cá")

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
                if not matched:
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
            "referenced_foods": sql_data.get("foods", [])[:4],
            "suggested_quick_replies": quick_replies,
            "ai_mode": nlg_result["mode"],
            "latency_ms": latency_ms,
            "cart_summary": cart_resp
        }

