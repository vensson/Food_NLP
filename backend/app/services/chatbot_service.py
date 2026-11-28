"""Chatbot Orchestrator Service integrating NLP modules with SQL repository and RAG."""
import json
import re
import time
import uuid
from typing import Dict, Any, List, Optional
import httpx
from sqlalchemy.orm import Session
from backend.app.models.entities import (
    Conversation, Message, RagDocument, ChatbotAnalytics, User, Order
)
from backend.app.repositories.food_repo import FoodRepository
from backend.app.services.order_service import CartService, OrderService
from nlp.intent_classification.classifier import IntentClassifier, MultiIntentClassifier
from nlp.entity_extraction.hybrid_extractor import HybridEntityExtractor
from nlp.dialogue_manager.dialogue_state import DialogueState, DialogueStateManager
from nlp.engine.culinary_orchestrator import (
    build_suggested_quick_replies,
    evaluate_combo_query,
    evaluate_find_or_recommend_food,
    evaluate_food_attribute_query,
    resolve_add_to_cart_plan,
    resolve_remove_food_match,
)
from nlp.recommendation.recommender import RecommendationEngine
from nlp.rag.rag_pipeline import CulinaryRAGPipeline
from backend.app.core.config import settings


class ChatbotService:
    def __init__(self):
        # Load trained local fallback intent model
        model_path = "models/intent_baseline_svm.joblib"
        self.intent_classifier = IntentClassifier(model_type="baseline_svm", model_path=model_path)
        self.multi_intent = MultiIntentClassifier(self.intent_classifier)
        self.entity_extractor = HybridEntityExtractor()

    @staticmethod
    def _try_rasa_webhook(
        raw_message: str,
        conversation_uid: str,
        user_id: Optional[int],
        session_key: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        """Forward user turn to Rasa Open Source REST webhook when available."""
        if settings.USE_RASA == "false":
            return None
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.post(
                    settings.RASA_SERVER_URL,
                    json={
                        "sender": conversation_uid,
                        "message": raw_message,
                        "metadata": {
                            "user_id": user_id,
                            "session_key": session_key or conversation_uid,
                        },
                    },
                )
            if resp.status_code != 200:
                return None
            events = resp.json()
            if not isinstance(events, list) or not events:
                return None

            texts: List[str] = []
            custom_data: Dict[str, Any] = {}
            for ev in events:
                if ev.get("text"):
                    texts.append(ev["text"])
                if isinstance(ev.get("custom"), dict):
                    custom_data.update(ev["custom"])

            if not texts and not custom_data:
                return None

            return {
                "text": "\n".join(texts).strip(),
                "detected_intent": custom_data.get("detected_intent"),
                "detected_entities": custom_data.get("detected_entities", {}),
                "referenced_foods": custom_data.get("referenced_foods", []),
                "cart_summary": custom_data.get("cart_summary"),
                "rag_sources": custom_data.get("rag_sources", []),
                "ai_mode": custom_data.get("ai_mode", "RASA_BOT"),
            }
        except Exception:
            if settings.USE_RASA == "true":
                raise
            return None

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

        # 1.5 Forward to Rasa Open Source server if running
        rasa_res = self._try_rasa_webhook(
            raw_message=raw_message,
            conversation_uid=conversation_uid,
            user_id=user.id if user else None,
            session_key=session_key,
        )
        if rasa_res:
            latency_ms = round((time.time() - start_time) * 1000, 2)
            cart = CartService.get_or_create_cart(db, user.id if user else None, session_key)
            cart_summary = rasa_res.get("cart_summary") or CartService.get_cart_response(db, cart)
            detected_intent = rasa_res.get("detected_intent") or self.intent_classifier.predict(raw_message)
            extracted_entities = rasa_res["detected_entities"] or self.entity_extractor.extract(raw_message)
            ref_foods = rasa_res.get("referenced_foods", [])
            ref_food_ids = [f["id"] for f in ref_foods]

            db.add(Message(
                conversation_id=conv.id,
                sender_role="USER",
                content=raw_message,
                detected_intent=detected_intent,
                detected_entities_json=json.dumps(extracted_entities, ensure_ascii=False),
            ))
            db.add(Message(
                conversation_id=conv.id,
                sender_role="ASSISTANT",
                content=rasa_res["text"],
                detected_intent=detected_intent,
                referenced_food_ids_json=json.dumps(ref_food_ids),
                rag_sources_json=json.dumps(rasa_res.get("rag_sources", []), ensure_ascii=False),
                latency_ms=latency_ms,
            ))
            db.add(ChatbotAnalytics(
                conversation_id=conv.id,
                intent=detected_intent,
                entities_json=json.dumps(extracted_entities, ensure_ascii=False),
                matched_food_ids_json=json.dumps(ref_food_ids),
                has_grounded_evidence=bool(ref_foods or rasa_res.get("rag_sources") or cart_summary.get("items")),
                response_time_ms=latency_ms,
                ai_mode=rasa_res.get("ai_mode", "RASA_BOT"),
            ))
            db.commit()
            return {
                "conversation_uid": conversation_uid,
                "sender_role": "ASSISTANT",
                "message": rasa_res["text"],
                "detected_intent": detected_intent,
                "detected_entities": extracted_entities,
                "referenced_foods": ref_foods,
                "suggested_quick_replies": ["Món nước dưới 60k", "Tìm món không cay", "Gợi ý combo 3 người 200k", "Xem giỏ hàng"],
                "ai_mode": rasa_res.get("ai_mode", "RASA_BOT"),
                "latency_ms": latency_ms,
                "cart_summary": cart_summary,
            }

        # 2. Parse current dialogue state (local fallback when Rasa server is offline)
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
            plan = resolve_add_to_cart_plan(raw_message, extracted_entities, updated_state, all_foods)
            added_names = []
            unavailable_names = []

            if plan["mode"] == "EXACT_ITEMS":
                for item in plan["items"]:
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
            elif plan["mode"] == "MULTIPLE_MATCHES":
                sql_data["foods"] = plan["candidates"]
                sql_data["show_all_candidates"] = True
                sql_data["ambiguous_add_keyword"] = plan["keyword"]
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
            f_match = resolve_remove_food_match(raw_message, extracted_entities, updated_state, all_foods)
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
            updated_state.last_suggested_food_ids = [f["id"] for f in all_foods[:4]]
            updated_state.last_suggested_food_names = [f["name"] for f in all_foods[:4]]

        # Multi-condition Food Search / Recommendation intents
        elif detected_intent in ("FIND_FOOD", "RECOMMEND_FOOD"):
            sql_data = evaluate_find_or_recommend_food(
                raw_message, extracted_entities, updated_state, all_foods
            )

        # Specific food attribute queries
        elif detected_intent in ("ASK_PRICE", "ASK_INGREDIENTS", "ASK_AVAILABILITY", "ASK_SPICY_LEVEL", "ASK_ALLERGENS", "ASK_DESCRIPTION"):
            detected_intent, sql_data = evaluate_food_attribute_query(
                raw_message, detected_intent, extracted_entities, updated_state, all_foods
            )

        elif detected_intent == "RECOMMEND_COMBO":
            sql_data = evaluate_combo_query(raw_message, updated_state, all_foods)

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

        # 9. Quick Replies (Context-aware conversational chips)
        quick_replies = build_suggested_quick_replies(detected_intent, updated_state, sql_data)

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

