"""Rasa SDK Custom Actions connecting Rasa NLU/Core with SmartFood DB & NLP pipeline."""
import json
import os
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Text

from rasa_sdk import Action, Tracker
from rasa_sdk.events import SlotSet
from rasa_sdk.executor import CollectingDispatcher

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlp.dialogue_manager.dialogue_state import DialogueState, DialogueStateManager
from nlp.engine.culinary_orchestrator import (
    evaluate_combo_query,
    evaluate_find_or_recommend_food,
    evaluate_food_attribute_query,
    resolve_add_to_cart_plan,
    resolve_remove_food_match,
)
from nlp.entity_extraction.rule_extractor import RuleBasedEntityExtractor
from nlp.rag.rag_pipeline import CulinaryRAGPipeline
from nlp.recommendation.recommender import RecommendationEngine

DB_PATH = os.getenv("SMARTFOOD_SQLITE_PATH", str(PROJECT_ROOT / "smartfood.db"))
ENTITY_EXTRACTOR = RuleBasedEntityExtractor()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def load_all_foods(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    foods = conn.execute(
        """
        SELECT f.*, c.name AS category_name, c.slug AS category_slug
        FROM foods f
        LEFT JOIN food_categories c ON f.category_id = c.id
        ORDER BY f.id
        """
    ).fetchall()

    attr_rows = conn.execute(
        """
        SELECT fam.food_id, fa.attribute_group, fa.value_code, fa.display_name
        FROM food_attribute_mappings fam
        JOIN food_attributes fa ON fam.attribute_id = fa.id
        """
    ).fetchall()
    attrs_by_food: Dict[int, List[sqlite3.Row]] = {}
    for r in attr_rows:
        attrs_by_food.setdefault(r["food_id"], []).append(r)

    ing_rows = conn.execute(
        """
        SELECT fi.food_id, i.id AS ingredient_id, i.name AS ingredient_name
        FROM food_ingredients fi
        JOIN ingredients i ON fi.ingredient_id = i.id
        """
    ).fetchall()
    alg_rows = conn.execute(
        """
        SELECT ia.ingredient_id, a.name AS allergen_name
        FROM ingredient_allergens ia
        JOIN allergens a ON ia.allergen_id = a.id
        """
    ).fetchall()
    algs_by_ing: Dict[int, List[str]] = {}
    for r in alg_rows:
        algs_by_ing.setdefault(r["ingredient_id"], []).append(r["allergen_name"])

    ings_by_food: Dict[int, List[str]] = {}
    algs_by_food: Dict[int, set] = {}
    for r in ing_rows:
        fid = r["food_id"]
        ings_by_food.setdefault(fid, []).append(r["ingredient_name"])
        for aname in algs_by_ing.get(r["ingredient_id"], []):
            algs_by_food.setdefault(fid, set()).add(aname)

    out: List[Dict[str, Any]] = []
    for f in foods:
        fid = f["id"]
        style = diet = spicy = temp = None
        flavors, meals = [], []
        for a in attrs_by_food.get(fid, []):
            grp, code = a["attribute_group"], a["value_code"]
            if grp == "FOOD_STYLE":
                style = code
            elif grp == "DIET":
                diet = code
            elif grp == "SPICY_LEVEL":
                spicy = code
            elif grp == "TEMPERATURE":
                temp = code
            elif grp == "FLAVOR":
                flavors.append(a["display_name"])
            elif grp == "MEAL_TIME":
                meals.append(a["display_name"])

        out.append(
            {
                "id": fid,
                "name": f["name"],
                "slug": f["slug"],
                "description": f["description"],
                "price": f["price"],
                "image_url": f["image_url"],
                "category_id": f["category_id"],
                "category_name": f["category_name"] or "",
                "category_slug": f["category_slug"] or "",
                "is_available": bool(f["is_available"]),
                "serving_size": f["serving_size"],
                "person_count_suitability": f["person_count_suitability"],
                "preparation_time": f["preparation_time"],
                "is_featured": bool(f["is_featured"]),
                "food_style": style,
                "diet_type": diet,
                "spicy_level": spicy,
                "spicy_level_name": {
                    "NONE": "Không cay",
                    "MILD": "Cay nhẹ",
                    "MEDIUM": "Cay vừa",
                    "HOT": "Cay nồng",
                }.get(spicy, "Không cay"),
                "temperature": temp,
                "flavors": flavors,
                "meal_times": meals,
                "ingredients": ings_by_food.get(fid, []),
                "allergens": list(algs_by_food.get(fid, set())),
                "allergen_data_verified": bool(f["allergen_data_verified"]),
                "cross_contamination_warning": f["cross_contamination_warning"],
                "rating_avg": f["rating_avg"],
                "rating_count": f["rating_count"],
                "search_count": f["search_count"],
                "variants": [],
            }
        )
    return out


def load_rag_docs(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    rows = conn.execute(
        "SELECT title, content, category FROM rag_documents WHERE is_approved = 1"
    ).fetchall()
    return [{"title": r["title"], "content": r["content"], "category": r["category"]} for r in rows]


def get_or_create_cart_id(
    conn: sqlite3.Connection, user_id: Optional[int], session_key: str
) -> int:
    row = None
    if user_id:
        row = conn.execute("SELECT id FROM carts WHERE user_id = ?", (user_id,)).fetchone()
    if not row and session_key:
        row = conn.execute("SELECT id FROM carts WHERE session_key = ?", (session_key,)).fetchone()
    if row:
        return int(row["id"])
    now = datetime.now(timezone.utc).isoformat()
    cur = conn.execute(
        "INSERT INTO carts (user_id, session_key, created_at, updated_at) VALUES (?, ?, ?, ?)",
        (user_id, session_key, now, now),
    )
    conn.commit()
    return int(cur.lastrowid)


def get_cart_summary(conn: sqlite3.Connection, cart_id: int) -> Dict[str, Any]:
    rows = conn.execute(
        """
        SELECT ci.id, ci.food_id, ci.quantity, ci.unit_price_snapshot, ci.note,
               f.name, f.image_url
        FROM cart_items ci
        JOIN foods f ON ci.food_id = f.id
        WHERE ci.cart_id = ?
        """,
        (cart_id,),
    ).fetchall()
    items = []
    total = 0
    total_items = 0
    for r in rows:
        sub = int(r["unit_price_snapshot"]) * int(r["quantity"])
        total += sub
        total_items += int(r["quantity"])
        items.append(
            {
                "id": r["id"],
                "food_id": r["food_id"],
                "name": r["name"],
                "image_url": r["image_url"],
                "quantity": r["quantity"],
                "unit_price": r["unit_price_snapshot"],
                "subtotal": sub,
                "note": r["note"],
            }
        )
    return {"items": items, "total_amount": total, "total_items": total_items}


def _extract_context(tracker: Tracker):
    raw_message = tracker.latest_message.get("text") or ""
    intent = (tracker.latest_message.get("intent") or {}).get("name") or "UNKNOWN"
    meta = tracker.latest_message.get("metadata") or {}
    session_key = meta.get("session_key") or tracker.sender_id or "default"
    user_id = meta.get("user_id")
    state_dict = json.loads(tracker.get_slot("dialogue_state_json") or "{}")
    current_state = DialogueState.from_dict(state_dict)
    extracted_entities = ENTITY_EXTRACTOR.extract(raw_message)
    return raw_message, intent, session_key, user_id, current_state, extracted_entities


def _emit_result(
    dispatcher: CollectingDispatcher,
    raw_message: str,
    intent: str,
    extracted_entities: Dict[str, Any],
    updated_state: DialogueState,
    sql_data: Dict[str, Any],
    cart_summary: Dict[str, Any],
    rag_docs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rag = CulinaryRAGPipeline(rag_docs)
    retrieved_docs = rag.retrieve_documents(raw_message, top_k=2)
    nlg = rag.generate_response(
        raw_message, intent, extracted_entities, sql_data, retrieved_docs, ai_mode="LOCAL_NLP_MODE"
    )
    foods = sql_data.get("foods", [])
    ref_foods = foods if sql_data.get("show_all_candidates") else foods[:4]
    payload = {
        "detected_intent": intent,
        "detected_entities": extracted_entities,
        "referenced_foods": ref_foods,
        "cart_summary": cart_summary,
        "rag_sources": nlg["sources"],
        "ai_mode": "RASA_BOT",
    }
    dispatcher.utter_message(text=nlg["text"], json_message=payload)
    return [
        SlotSet("dialogue_state_json", json.dumps(updated_state.to_dict(), ensure_ascii=False)),
        SlotSet("last_referenced_food", updated_state.last_referenced_food),
        SlotSet("food_name", updated_state.food_name),
    ]


class ActionFindOrRecommendFood(Action):
    def name(self) -> Text:
        return "action_find_or_recommend_food"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]):
        raw_message, intent, session_key, user_id, state, ents = _extract_context(tracker)
        updated_state = DialogueStateManager.update_state(state, intent, ents, raw_message)
        with _connect() as conn:
            all_foods = load_all_foods(conn)
            rag_docs = load_rag_docs(conn)
            cart_id = get_or_create_cart_id(conn, user_id, session_key)
            cart_summary = get_cart_summary(conn, cart_id)
        sql_data = evaluate_find_or_recommend_food(raw_message, ents, updated_state, all_foods)
        return _emit_result(dispatcher, raw_message, intent, ents, updated_state, sql_data, cart_summary, rag_docs)


class ActionAskFoodAttribute(Action):
    def name(self) -> Text:
        return "action_ask_food_attribute"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]):
        raw_message, intent, session_key, user_id, state, ents = _extract_context(tracker)
        updated_state = DialogueStateManager.update_state(state, intent, ents, raw_message)
        with _connect() as conn:
            all_foods = load_all_foods(conn)
            rag_docs = load_rag_docs(conn)
            cart_id = get_or_create_cart_id(conn, user_id, session_key)
            cart_summary = get_cart_summary(conn, cart_id)
        final_intent, sql_data = evaluate_food_attribute_query(
            raw_message, intent, ents, updated_state, all_foods
        )
        return _emit_result(dispatcher, raw_message, final_intent, ents, updated_state, sql_data, cart_summary, rag_docs)


class ActionRecommendCombo(Action):
    def name(self) -> Text:
        return "action_recommend_combo"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]):
        raw_message, intent, session_key, user_id, state, ents = _extract_context(tracker)
        updated_state = DialogueStateManager.update_state(state, intent, ents, raw_message)
        with _connect() as conn:
            all_foods = load_all_foods(conn)
            rag_docs = load_rag_docs(conn)
            cart_id = get_or_create_cart_id(conn, user_id, session_key)
            cart_summary = get_cart_summary(conn, cart_id)
        sql_data = evaluate_combo_query(raw_message, updated_state, all_foods)
        return _emit_result(dispatcher, raw_message, intent, ents, updated_state, sql_data, cart_summary, rag_docs)


class ActionAddToCart(Action):
    def name(self) -> Text:
        return "action_add_to_cart"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]):
        raw_message, intent, session_key, user_id, state, ents = _extract_context(tracker)
        updated_state = DialogueStateManager.update_state(state, intent, ents, raw_message)
        sql_data: Dict[str, Any] = {"foods": []}
        with _connect() as conn:
            all_foods = load_all_foods(conn)
            rag_docs = load_rag_docs(conn)
            cart_id = get_or_create_cart_id(conn, user_id, session_key)
            plan = resolve_add_to_cart_plan(raw_message, ents, updated_state, all_foods)
            added_names, unavail_names = [], []

            if plan["mode"] == "EXACT_ITEMS":
                now = datetime.now(timezone.utc).isoformat()
                for item in plan["items"]:
                    f_match = next(
                        (f for f in all_foods if item["food_name"].lower() in f["name"].lower()),
                        None,
                    )
                    if not f_match:
                        continue
                    if not f_match["is_available"]:
                        unavail_names.append(f_match["name"])
                        continue
                    qty = int(item.get("quantity", 1))
                    ex = conn.execute(
                        "SELECT id, quantity FROM cart_items WHERE cart_id = ? AND food_id = ?",
                        (cart_id, f_match["id"]),
                    ).fetchone()
                    if ex:
                        conn.execute(
                            "UPDATE cart_items SET quantity = ? WHERE id = ?",
                            (int(ex["quantity"]) + qty, ex["id"]),
                        )
                    else:
                        conn.execute(
                            """
                            INSERT INTO cart_items (cart_id, food_id, quantity, selected_options_json, unit_price_snapshot, created_at)
                            VALUES (?, ?, ?, '[]', ?, ?)
                            """,
                            (cart_id, f_match["id"], qty, f_match["price"], now),
                        )
                    conn.commit()
                    added_names.append({"name": f_match["name"], "quantity": qty})
            elif plan["mode"] == "MULTIPLE_MATCHES":
                sql_data["foods"] = plan["candidates"]
                sql_data["show_all_candidates"] = True
                sql_data["ambiguous_add_keyword"] = plan["keyword"]
                sql_data["add_to_cart_status"] = "MULTIPLE_MATCHES"

            if added_names:
                sql_data["add_to_cart_status"] = "ADDED"
                sql_data["added_items"] = added_names
            elif unavail_names and not sql_data.get("add_to_cart_status"):
                sql_data["add_to_cart_status"] = "OUT_OF_STOCK"
                sql_data["unavailable_food_name"] = unavail_names[0]
            elif not sql_data.get("add_to_cart_status"):
                sql_data["add_to_cart_status"] = "NOT_FOUND"
                sql_data["foods"] = RecommendationEngine.recommend_single(all_foods, top_k=4, sort_by="rating")

            cart_summary = get_cart_summary(conn, cart_id)
            sql_data["cart_items"] = added_names if added_names else cart_summary["items"]
            sql_data["total_amount"] = cart_summary["total_amount"]

        return _emit_result(dispatcher, raw_message, intent, ents, updated_state, sql_data, cart_summary, rag_docs)


class ActionRemoveFromCart(Action):
    def name(self) -> Text:
        return "action_remove_from_cart"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]):
        raw_message, intent, session_key, user_id, state, ents = _extract_context(tracker)
        updated_state = DialogueStateManager.update_state(state, intent, ents, raw_message)
        sql_data: Dict[str, Any] = {"foods": []}
        with _connect() as conn:
            all_foods = load_all_foods(conn)
            rag_docs = load_rag_docs(conn)
            cart_id = get_or_create_cart_id(conn, user_id, session_key)
            f_match = resolve_remove_food_match(raw_message, ents, updated_state, all_foods)
            if f_match:
                ex = conn.execute(
                    "SELECT id, quantity FROM cart_items WHERE cart_id = ? AND food_id = ?",
                    (cart_id, f_match["id"]),
                ).fetchone()
                if ex:
                    rem_qty = updated_state.quantity or 1
                    if int(ex["quantity"]) > rem_qty:
                        conn.execute(
                            "UPDATE cart_items SET quantity = ? WHERE id = ?",
                            (int(ex["quantity"]) - rem_qty, ex["id"]),
                        )
                    else:
                        conn.execute("DELETE FROM cart_items WHERE id = ?", (ex["id"],))
                    conn.commit()
                    sql_data["removed_food_name"] = f_match["name"]
            cart_summary = get_cart_summary(conn, cart_id)
            sql_data["cart_items"] = cart_summary["items"]
            sql_data["total_amount"] = cart_summary["total_amount"]
        return _emit_result(dispatcher, raw_message, intent, ents, updated_state, sql_data, cart_summary, rag_docs)


class ActionViewCart(Action):
    def name(self) -> Text:
        return "action_view_cart"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]):
        raw_message, intent, session_key, user_id, state, ents = _extract_context(tracker)
        updated_state = DialogueStateManager.update_state(state, intent, ents, raw_message)
        with _connect() as conn:
            rag_docs = load_rag_docs(conn)
            cart_id = get_or_create_cart_id(conn, user_id, session_key)
            cart_summary = get_cart_summary(conn, cart_id)
        sql_data = {"foods": [], "cart_items": cart_summary["items"], "total_amount": cart_summary["total_amount"]}
        return _emit_result(dispatcher, raw_message, intent, ents, updated_state, sql_data, cart_summary, rag_docs)


class ActionCreateOrder(Action):
    def name(self) -> Text:
        return "action_create_order"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]):
        raw_message, intent, session_key, user_id, state, ents = _extract_context(tracker)
        was_pending = state.pending_order_confirmation
        updated_state = DialogueStateManager.update_state(state, intent, ents, raw_message)
        sql_data: Dict[str, Any] = {"foods": []}
        with _connect() as conn:
            rag_docs = load_rag_docs(conn)
            cart_id = get_or_create_cart_id(conn, user_id, session_key)
            cart_summary = get_cart_summary(conn, cart_id)
            sql_data["cart_items"] = cart_summary["items"]
            sql_data["total_amount"] = cart_summary["total_amount"]
            is_confirming = was_pending and any(
                w in raw_message.lower() for w in ("xác nhận", "đồng ý", "hoàn tất", "chắc chắn")
            )
            if is_confirming and cart_summary["items"]:
                subtotal = cart_summary["total_amount"]
                ship = 0 if subtotal >= 150000 else 15000
                total_amt = subtotal + ship
                order_code = f"SF{uuid.uuid4().hex[:8].upper()}"
                now = datetime.now(timezone.utc).isoformat()
                cur = conn.execute(
                    """
                    INSERT INTO orders (
                        order_code, user_id, conversation_uid, recipient_name, recipient_phone,
                        delivery_address, payment_method, status, subtotal_amount, shipping_fee,
                        total_amount, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'COD', 'PENDING', ?, ?, ?, ?, ?)
                    """,
                    (
                        order_code,
                        user_id,
                        tracker.sender_id,
                        "Khách hàng SmartFood",
                        "0900000000",
                        "Giao tận nơi / Nhận tại quán",
                        subtotal,
                        ship,
                        total_amt,
                        now,
                        now,
                    ),
                )
                order_id = int(cur.lastrowid)
                for it in cart_summary["items"]:
                    conn.execute(
                        """
                        INSERT INTO order_items (order_id, food_id, food_name_snapshot, quantity, unit_price, selected_options_json, subtotal)
                        VALUES (?, ?, ?, ?, ?, '[]', ?)
                        """,
                        (order_id, it["food_id"], it["name"], it["quantity"], it["unit_price"], it["subtotal"]),
                    )
                conn.execute("DELETE FROM cart_items WHERE cart_id = ?", (cart_id,))
                conn.commit()
                updated_state.pending_order_confirmation = False
                cart_summary = get_cart_summary(conn, cart_id)
                sql_data["created_order"] = {
                    "order_code": order_code,
                    "total_amount": total_amt,
                    "status": "PENDING",
                }
                sql_data["total_amount"] = total_amt

        return _emit_result(dispatcher, raw_message, intent, ents, updated_state, sql_data, cart_summary, rag_docs)


class ActionTrackOrder(Action):
    def name(self) -> Text:
        return "action_track_order"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]):
        raw_message, intent, session_key, user_id, state, ents = _extract_context(tracker)
        updated_state = DialogueStateManager.update_state(state, intent, ents, raw_message)
        with _connect() as conn:
            rag_docs = load_rag_docs(conn)
            cart_id = get_or_create_cart_id(conn, user_id, session_key)
            cart_summary = get_cart_summary(conn, cart_id)
            if user_id:
                rows = conn.execute(
                    "SELECT order_code, status, total_amount FROM orders WHERE user_id = ? ORDER BY created_at DESC LIMIT 5",
                    (user_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT order_code, status, total_amount FROM orders WHERE conversation_uid = ? ORDER BY created_at DESC LIMIT 5",
                    (tracker.sender_id,),
                ).fetchall()
        sql_data = {
            "foods": [],
            "orders": [
                {"order_code": r["order_code"], "status": r["status"], "total_amount": r["total_amount"]}
                for r in rows
            ],
        }
        return _emit_result(dispatcher, raw_message, intent, ents, updated_state, sql_data, cart_summary, rag_docs)


class ActionAskRestaurantInfo(Action):
    def name(self) -> Text:
        return "action_ask_restaurant_info"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]):
        raw_message, intent, session_key, user_id, state, ents = _extract_context(tracker)
        updated_state = DialogueStateManager.update_state(state, intent, ents, raw_message)
        with _connect() as conn:
            rag_docs = load_rag_docs(conn)
            cart_id = get_or_create_cart_id(conn, user_id, session_key)
            cart_summary = get_cart_summary(conn, cart_id)
        return _emit_result(dispatcher, raw_message, intent, ents, updated_state, {"foods": []}, cart_summary, rag_docs)


class ActionAskFoodCategory(Action):
    def name(self) -> Text:
        return "action_ask_food_category"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]):
        raw_message, intent, session_key, user_id, state, ents = _extract_context(tracker)
        updated_state = DialogueStateManager.update_state(state, intent, ents, raw_message)
        with _connect() as conn:
            all_foods = load_all_foods(conn)
            rag_docs = load_rag_docs(conn)
            cart_id = get_or_create_cart_id(conn, user_id, session_key)
            cart_summary = get_cart_summary(conn, cart_id)
        return _emit_result(
            dispatcher, raw_message, intent, ents, updated_state, {"foods": all_foods[:8]}, cart_summary, rag_docs
        )


class ActionHandleUnknown(Action):
    def name(self) -> Text:
        return "action_handle_unknown"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]):
        raw_message, _, session_key, user_id, state, ents = _extract_context(tracker)
        updated_state = DialogueStateManager.update_state(state, "UNKNOWN", ents, raw_message)
        with _connect() as conn:
            rag_docs = load_rag_docs(conn)
            cart_id = get_or_create_cart_id(conn, user_id, session_key)
            cart_summary = get_cart_summary(conn, cart_id)
        return _emit_result(dispatcher, raw_message, "UNKNOWN", ents, updated_state, {"foods": []}, cart_summary, rag_docs)


class ActionDefaultFallback(Action):
    def name(self) -> Text:
        return "action_default_fallback"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]):
        return ActionHandleUnknown().run(dispatcher, tracker, domain)
