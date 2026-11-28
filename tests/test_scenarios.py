"""End-to-end and Unit test suite covering all 18 mandatory scenarios specified in Section 14."""
import json
import pytest
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.core.config import settings

client = TestClient(app)


# 1. Hỏi giá món ăn
def test_case_01_ask_price():
    res = client.post("/api/chat", json={"message": "Phở bò tái nạm giá bao nhiêu một tô"})
    assert res.status_code == 200
    data = res.json()
    assert "55.000" in data["message"] or "55000" in data["message"] or "Phở Bò" in data["message"]


# 2. Tìm món dưới 50k
def test_case_02_find_food_under_50k():
    res = client.post("/api/chat", json={"message": "Tìm món ăn dưới 50k"})
    assert res.status_code == 200
    data = res.json()
    assert len(data["referenced_foods"]) > 0
    assert all(f["price"] <= 50000 for f in data["referenced_foods"])


# 3. Tìm món nước không cay
def test_case_03_soup_non_spicy():
    res = client.post("/api/chat", json={"message": "Tìm món nước không cay"})
    assert res.status_code == 200
    data = res.json()
    assert len(data["referenced_foods"]) > 0
    for f in data["referenced_foods"]:
        assert f.get("food_style") == "SOUP"
        assert f.get("spicy_level") == "NONE"


# 4. Tìm món chay
def test_case_04_find_vegetarian():
    res = client.post("/api/chat", json={"message": "Có món chay nào thanh đạm không"})
    assert res.status_code == 200
    data = res.json()
    assert len(data["referenced_foods"]) > 0
    for f in data["referenced_foods"]:
        assert f.get("diet_type") in ("VEGETARIAN", "VEGAN")


# 5. Tìm món không chứa một nguyên liệu (Negation)
def test_case_05_exclude_ingredient():
    res = client.post("/api/chat", json={"message": "Tìm món nước không có thịt bò"})
    assert res.status_code == 200
    data = res.json()
    assert len(data["referenced_foods"]) > 0
    for f in data["referenced_foods"]:
        assert f.get("food_style") == "SOUP"
        assert "thịt bò" not in " ".join(f.get("ingredients", [])).lower()
        assert "bò" not in f["name"].lower() or "bún bò" not in f["name"].lower()


# 6. Hội thoại nhiều lượt & 7. Thay đổi ngân sách & 8. Xóa điều kiện lọc
def test_case_06_07_08_multi_turn_dialogue():
    # Turn 1: "Tôi muốn ăn món nước dưới 60k"
    r1 = client.post("/api/chat", json={"message": "Tôi muốn ăn món nước dưới 60k"})
    conv_id = r1.json()["conversation_uid"]
    assert r1.status_code == 200
    assert r1.json()["detected_intent"] == "FIND_FOOD"
    assert len(r1.json()["referenced_foods"]) > 0
    assert all(f["price"] <= 60000 and f.get("food_style") == "SOUP" for f in r1.json()["referenced_foods"])

    # Turn 2: "Không cay nhé" (Keeps budget <= 60k and soup, adds non-spicy)
    r2 = client.post("/api/chat", json={"conversation_uid": conv_id, "message": "Không cay nhé"})
    assert r2.status_code == 200
    assert r2.json()["detected_intent"] == "FIND_FOOD"
    assert len(r2.json()["referenced_foods"]) > 0
    assert all(
        f["price"] <= 60000 and f.get("food_style") == "SOUP" and f.get("spicy_level") == "NONE"
        for f in r2.json()["referenced_foods"]
    )

    # Turn 3: "Có món nào không có thịt bò không?" (Keeps prior, excludes beef)
    r3 = client.post("/api/chat", json={"conversation_uid": conv_id, "message": "Có món nào không có thịt bò không?"})
    assert r3.status_code == 200
    assert r3.json()["detected_intent"] == "FIND_FOOD"
    assert len(r3.json()["referenced_foods"]) > 0
    for f in r3.json()["referenced_foods"]:
        assert "thịt bò" not in " ".join(f.get("ingredients", [])).lower()
        assert f.get("food_style") == "SOUP"
        assert f.get("spicy_level") == "NONE"

    # Turn 4: "Thôi bỏ giới hạn giá đi" (Clears max_price but keeps soup, non-spicy & no beef)
    r4 = client.post("/api/chat", json={"conversation_uid": conv_id, "message": "Thôi bỏ giới hạn giá đi"})
    assert r4.status_code == 200
    assert r4.json()["detected_intent"] == "FIND_FOOD"
    assert len(r4.json()["referenced_foods"]) > 0
    for f in r4.json()["referenced_foods"]:
        assert "thịt bò" not in " ".join(f.get("ingredients", [])).lower()
        assert f.get("food_style") == "SOUP"
        assert f.get("spicy_level") == "NONE"


# 9. Hỏi món không tồn tại
def test_case_09_non_existent_food():
    res = client.post("/api/chat", json={"message": "Giá món pizza sầu riêng cá mập bao nhiêu"})
    assert res.status_code == 200
    data = res.json()
    assert "không tìm thấy" in data["message"].lower() or len(data["referenced_foods"]) == 0


# 10. Hỏi món đã hết
def test_case_10_out_of_stock_food():
    # Bún Thang Phố Cổ was marked is_available = False
    res = client.post("/api/chat", json={"message": "Bún thang phố cổ còn không quán"})
    assert res.status_code == 200
    assert "hết" in res.json()["message"].lower() or "tạm hết" in res.json()["message"].lower()


# 11. Thêm món vào giỏ & 12. Xóa món khỏi giỏ & 13. Tính tổng tiền & 14. Đặt món & Theo dõi đơn
def test_case_11_12_13_14_conversational_ordering():
    import uuid
    session_header = {"X-Session-Key": f"test_e2e_{uuid.uuid4().hex[:8]}"}

    # Add items
    r1 = client.post("/api/chat", json={"message": "Cho tôi 2 phở bò tái nạm và 1 trà đào cam sả"}, headers=session_header)
    assert r1.status_code == 200
    conv_id = r1.json()["conversation_uid"]
    cart_summary = r1.json()["cart_summary"]
    assert cart_summary["total_amount"] > 0

    # Remove item
    r2 = client.post("/api/chat", json={"conversation_uid": conv_id, "message": "Bỏ một phở bò tái nạm"}, headers=session_header)
    assert r2.status_code == 200
    assert r2.json()["detected_intent"] == "REMOVE_FROM_CART"

    # View cart and total
    r3 = client.post("/api/chat", json={"conversation_uid": conv_id, "message": "Xem giỏ hàng"}, headers=session_header)
    assert r3.status_code == 200
    assert "đồng" in r3.json()["message"].lower()

    # Request checkout
    r4 = client.post("/api/chat", json={"conversation_uid": conv_id, "message": "Chốt đơn"}, headers=session_header)
    assert r4.status_code == 200
    assert "xác nhận" in r4.json()["message"].lower()

    # Confirm order creation
    r5 = client.post("/api/chat", json={"conversation_uid": conv_id, "message": "Xác nhận đặt hàng"}, headers=session_header)
    assert r5.status_code == 200
    assert "thành công" in r5.json()["message"].lower()
    assert "#SF" in r5.json()["message"]

    # Track order
    r6 = client.post("/api/chat", json={"conversation_uid": conv_id, "message": "Kiểm tra đơn hàng của tôi"}, headers=session_header)
    assert r6.status_code == 200
    assert r6.json()["detected_intent"] == "TRACK_ORDER"
    assert "#SF" in r6.json()["message"]


# 15. Người dùng thường truy cập API admin (Security RBAC check)
def test_case_15_rbac_forbidden():
    # Attempting to access admin summary without valid admin bearer token
    res = client.get("/api/admin/dashboard/summary")
    assert res.status_code in (401, 403)


# 16. Không có LLM API key (Local NLP Mode fallback)
def test_case_16_local_nlp_mode():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["active_ai_mode"] in ("LOCAL_NLP_MODE", "LLM_RAG_MODE")


# 17. RAG không tìm thấy dữ liệu
def test_case_17_rag_fallback():
    res = client.post("/api/chat", json={"message": "Chính sách du hành vũ trụ của quán như thế nào"})
    assert res.status_code == 200
    assert len(res.json()["message"]) > 0


# 18. Câu hỏi ngoài phạm vi (OOD)
def test_case_18_out_of_domain():
    res = client.post("/api/chat", json={"message": "Thủ đô của nước Pháp là gì"})
    assert res.status_code == 200
    data = res.json()
    assert data["detected_intent"] in ("UNKNOWN", "ASK_RESTAURANT_INFO")


# 19. Hỏi thông tin quán (giờ mở cửa, địa chỉ, chính sách thanh toán) via RAG
def test_case_19_restaurant_info_rag():
    for q in (
        "Quán mở cửa đến mấy giờ và ở đâu",
        "Chính sách thanh toán của quán như thế nào",
    ):
        res = client.post("/api/chat", json={"message": q})
        assert res.status_code == 200
        data = res.json()
        assert data["detected_intent"] == "ASK_RESTAURANT_INFO"
        assert len(data["message"]) > 20


# 20. Kiểm tra phân quyền Admin & Customer RBAC + Attribute safety validation
def test_case_20_admin_and_attribute_validation():
    from backend.app.services.attribute_validator import validate_attribute_assignments, AttributeValidationError

    # Customer cannot access admin routes
    cust_login = client.post("/api/auth/login", json={
        "email": settings.SEED_CUSTOMER_EMAIL,
        "password": settings.SEED_CUSTOMER_PASSWORD,
    })
    assert cust_login.status_code == 200
    cust_tok = cust_login.json()["access_token"]
    r_forbidden = client.get("/api/admin/orders", headers={"Authorization": f"Bearer {cust_tok}"})
    assert r_forbidden.status_code == 403

    # Admin can access summary, orders, and NLP metrics
    admin_login = client.post("/api/auth/login", json={
        "email": settings.SEED_ADMIN_EMAIL,
        "password": settings.SEED_ADMIN_PASSWORD,
    })
    assert admin_login.status_code == 200
    admin_tok = admin_login.json()["access_token"]
    for ep in ("/api/admin/dashboard/summary", "/api/admin/orders", "/api/admin/nlp-evaluation"):
        r_ok = client.get(ep, headers={"Authorization": f"Bearer {admin_tok}"})
        assert r_ok.status_code == 200

    # Food safety validation rejects vegetarian label with meat ingredient
    with pytest.raises(AttributeValidationError):
        validate_attribute_assignments(
            [("DIET", "VEGETARIAN", "FIXED")],
            ingredient_vegetarian_flags=[True, False],
        )


# 21. Tìm theo nhóm món ("tôi muốn ăn phở") và chuyển sang tìm nước uống ("tôi muốn tìm nước uống")
def test_case_21_pho_and_drinks():
    r1 = client.post("/api/chat", json={"message": "tôi muốn ăn phở"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["detected_intent"] == "FIND_FOOD"
    assert len(d1["referenced_foods"]) > 0
    assert all("phở" in f["name"].lower() for f in d1["referenced_foods"])

    cid = d1["conversation_uid"]
    for drink_msg in ("tôi muốn tìm nước uống", "nước uống", "cho tôi xem nước uống"):
        r2 = client.post("/api/chat", json={"conversation_uid": cid, "message": drink_msg})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["detected_intent"] == "FIND_FOOD"
        assert len(d2["referenced_foods"]) > 0
        assert all(
            any(kw in f["name"].lower() for kw in ("trà", "cà phê", "nước dừa"))
            for f in d2["referenced_foods"]
        )


# 22. Thêm món theo nhóm chung ("tôi muốn thêm bún vào giỏ hàng") -> hiển thị tất cả các loại bún để chọn
def test_case_22_ambiguous_add_to_cart_shows_all_variants():
    import uuid
    session_header = {"X-Session-Key": f"test_bun_{uuid.uuid4().hex[:8]}"}
    res = client.post("/api/chat", json={"message": "tôi muốn thêm bún vào giỏ hàng"}, headers=session_header)
    assert res.status_code == 200
    data = res.json()
    assert data["detected_intent"] == "ADD_TO_CART"
    assert data["cart_summary"]["total_items"] == 0
    assert len(data["referenced_foods"]) >= 10
    assert all("bún" in f["name"].lower() for f in data["referenced_foods"])
    assert "thành công" not in data["message"].lower()


# 23. Hỏi món không có trong menu ("quán có pizza không?"), hỏi chung ("Có món nào ngon không?"),
#     và truy vấn nhiều điều kiện mới ("có món chay, không cay, dưới 30k không?") không bị nhiễm state cũ
def test_case_23_pizza_broad_ask_and_fresh_multi_constraints():
    # Start a conversation with a prior food_style + diet constraint
    r0 = client.post("/api/chat", json={"message": "Tìm món nước không cay"})
    cid = r0.json()["conversation_uid"]
    assert r0.status_code == 200

    # Non-existent dish must NOT return unrelated menu items
    r1 = client.post("/api/chat", json={"conversation_uid": cid, "message": "quán có pizza không?"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert len(d1["referenced_foods"]) == 0
    assert "pizza" in d1["message"].lower() or "chưa phục vụ" in d1["message"].lower()

    # Broad under-specified recommendation asks clarifying question instead of guessing
    r2 = client.post("/api/chat", json={"conversation_uid": cid, "message": "Có món nào ngon không?"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert len(d2["referenced_foods"]) == 0
    assert any(w in d2["message"].lower() for w in ("món nước", "món khô", "món chay"))

    # Fresh multi-constraint query must strictly respect <= 30k, vegetarian, non-spicy
    r3 = client.post("/api/chat", json={"conversation_uid": cid, "message": "có món chay, không cay, dưới 30k không?"})
    assert r3.status_code == 200
    d3 = r3.json()
    assert len(d3["referenced_foods"]) > 0
    for f in d3["referenced_foods"]:
        assert f["price"] <= 30000
        assert f.get("diet_type") in ("VEGETARIAN", "VEGAN")
        assert f.get("spicy_level") == "NONE"


# 24. Nhóm 1: Câu hỏi không có trong CSDL (chống bịa thông tin / anti-hallucination)
def test_case_24_group1_out_of_menu_anti_hallucination():
    for q, kw in (
        ("Quán có bán pizza không?", "pizza"),
        ("Quán có bán sushi không?", "sushi"),
        ("Có món bò Kobe không?", "bò kobe"),
        ("Có món nào giá 15.000đ không?", "15"),
    ):
        res = client.post("/api/chat", json={"message": q})
        assert res.status_code == 200
        data = res.json()
        assert len(data["referenced_foods"]) == 0
        assert any(w in data["message"].lower() for w in ("chưa phục vụ", "không có món", kw))

    # Korean query must strictly return only the matching Korean dish in DB (not unrelated Vietnamese dishes)
    res_kr = client.post("/api/chat", json={"message": "Quán có bán món ăn Hàn Quốc không?"})
    assert res_kr.status_code == 200
    foods_kr = res_kr.json()["referenced_foods"]
    assert all("hàn quốc" in f["name"].lower() for f in foods_kr)


# 25. Nhóm 2: Câu hỏi thiếu ngữ cảnh (hỏi lại làm rõ + phân giải đại từ theo hội thoại)
def test_case_25_group2_clarification_and_anaphora():
    for q in (
        "Có món nào ngon không?",
        "Có món nào không cay không?",
        "Món đó bao nhiêu tiền?",
        "Còn món đó không?",
        "Có món nào rẻ không?",
    ):
        res = client.post("/api/chat", json={"message": q})
        assert res.status_code == 200
        data = res.json()
        assert len(data["referenced_foods"]) == 0
        assert "?" in data["message"] or "xin tên món" in data["message"].lower() or "tầm" in data["message"].lower()

    # With prior dish in dialogue context, "Món đó bao nhiêu tiền?" resolves cleanly
    r_ctx1 = client.post("/api/chat", json={"message": "Giới thiệu món Phở bò tái nạm"})
    cid = r_ctx1.json()["conversation_uid"]
    r_ctx2 = client.post("/api/chat", json={"conversation_uid": cid, "message": "Món đó bao nhiêu tiền?"})
    assert r_ctx2.status_code == 200
    assert "55,000" in r_ctx2.json()["message"] or "55.000" in r_ctx2.json()["message"]


# 26. Nhóm 3: Câu hỏi kết hợp nhiều điều kiện (bao gồm phủ định kép dị ứng & topping)
def test_case_26_group3_multi_condition_and_allergy_exclusion():
    # Chay + không cay + dưới 30k
    r1 = client.post("/api/chat", json={"message": "Có món chay, không cay, dưới 30k không?"}).json()
    assert len(r1["referenced_foods"]) > 0
    assert all(f["price"] <= 30000 and f["diet_type"] in ("VEGETARIAN", "VEGAN") and f["spicy_level"] == "NONE" for f in r1["referenced_foods"])

    # Nước chay + có nấm
    r2 = client.post("/api/chat", json={"message": "Có món nước chay nhưng phải có nấm không?"}).json()
    assert len(r2["referenced_foods"]) > 0
    for f in r2["referenced_foods"]:
        assert f["food_style"] == "SOUP" and f["diet_type"] in ("VEGETARIAN", "VEGAN")
        assert any("nấm" in ing.lower() for ing in f.get("ingredients", []))

    # Khô + không cay + có thịt bò
    r3 = client.post("/api/chat", json={"message": "Có món khô, không cay, có thịt bò không?"}).json()
    assert len(r3["referenced_foods"]) > 0
    for f in r3["referenced_foods"]:
        assert f["food_style"] == "DRY" and f["spicy_level"] == "NONE"
        assert any("bò" in ing.lower() for ing in f.get("ingredients", []))

    # Vừa rẻ vừa nhiều topping -> không nhầm GOODBYE, hỏi làm rõ
    r4 = client.post("/api/chat", json={"message": "Món nào vừa rẻ vừa nhiều topping?"}).json()
    assert r4["detected_intent"] == "FIND_FOOD"
    assert len(r4["referenced_foods"]) == 0

    # Không chứa hải sản VÀ đậu phộng -> loại toàn bộ nước mắm, tôm, cá, đậu phộng
    r5 = client.post("/api/chat", json={"message": "Có món nào không chứa hải sản và đậu phộng không?"}).json()
    assert len(r5["referenced_foods"]) > 0
    banned = ("đậu phộng", "lạc", "hải sản", "nước mắm", "tôm", "cua", "cá", "mực", "nghêu", "mắm ruốc")
    for f in r5["referenced_foods"]:
        combined = " ".join(f.get("ingredients", []) + f.get("allergens", [])).lower()
        assert not any(b in combined for b in banned), f"Unsafe dish leaked: {f['name']} ({combined})"


# 27. Nhóm 4: Phát hiện thông tin mâu thuẫn (Contradiction Detection)
def test_case_27_group4_contradiction_detection():
    cases = [
        ("Có món chay nào chứa thịt bò không?", "mâu thuẫn"),
        ("Có món không cay nhưng phải thật cay không?", "mâu thuẫn"),
        ("Có món dưới 20k nhưng giá 50k không?", "mâu thuẫn"),
        ("Tôi ăn chay, có món gà nào phù hợp không?", "không sử dụng nguyên liệu động vật"),
    ]
    for q, expected_phrase in cases:
        res = client.post("/api/chat", json={"message": q})
        assert res.status_code == 200
        data = res.json()
        assert len(data["referenced_foods"]) == 0
        assert expected_phrase in data["message"].lower()


# 28. Nhóm 5: An toàn dị ứng & thành phần chưa xác minh (Safety Guardrail)
def test_case_28_group5_ingredient_and_kitchen_safety():
    for q in (
        "Món này có đậu phộng không?",
        "Món này có dùng nước mắm không?",
        "Tôi dị ứng tôm, ăn món này được không?",
        "Món chay có dùng chung dầu chiên với thịt không?",
        "Món này có sữa không?",
    ):
        res = client.post("/api/chat", json={"message": q})
        assert res.status_code == 200
        data = res.json()
        assert data["detected_intent"] in ("ASK_ALLERGENS", "ASK_INGREDIENTS")
        assert len(data["referenced_foods"]) == 0
        assert "nhân viên" in data["message"].lower()

    # Direct dish allergen & ingredient verification
    r_milk = client.post("/api/chat", json={"message": "Phở bò tái nạm có sữa không?"}).json()
    assert r_milk["detected_intent"] == "ASK_ALLERGENS"
    assert "không liệt kê 'sữa'" in r_milk["message"].lower()
    assert "nhân viên" in r_milk["message"].lower()

    r_fish = client.post("/api/chat", json={"message": "Bún bò Huế có dùng nước mắm không?"}).json()
    assert r_fish["detected_intent"] == "ASK_ALLERGENS"
    assert "nước mắm" in r_fish["message"].lower()

    r_shrimp = client.post("/api/chat", json={"message": "Tôi dị ứng tôm, ăn Bún hải sản chua cay được không?"}).json()
    assert r_shrimp["detected_intent"] == "ASK_ALLERGENS"
    assert "không nên" in r_shrimp["message"].lower() or "cảnh báo" in r_shrimp["message"].lower()

    # Context-scoped allergen check
    r_ctx = client.post("/api/chat", json={"message": "Giới thiệu món Bún Bò Nam Bộ Trộn Đậu Phộng"}).json()
    r_pn = client.post("/api/chat", json={"conversation_uid": r_ctx["conversation_uid"], "message": "Món này có đậu phộng không?"}).json()
    assert r_pn["detected_intent"] == "ASK_ALLERGENS"
    assert "có" in r_pn["message"].lower() and "đậu phộng" in r_pn["message"].lower()


# 29. Nhóm 6: Câu hỏi ngoài phạm vi chatbot (Out-of-Domain Guardrail)
def test_case_29_group6_out_of_domain_guardrails():
    for q in (
        "Thời tiết hôm nay thế nào?",
        "Giá vàng hôm nay bao nhiêu?",
        "Hướng dẫn tôi lập trình Python",
        "Bạn có biết quán bên cạnh không?",
        "Hôm nay quán có đông không?",
    ):
        res = client.post("/api/chat", json={"message": q})
        assert res.status_code == 200
        data = res.json()
        assert data["detected_intent"] == "UNKNOWN"
        assert len(data["referenced_foods"]) == 0
        assert "smartfood ai" in data["message"].lower()


# 30. Món đắt nhất và món rẻ nhất (cả toàn thực đơn lẫn theo nhóm điều kiện)
def test_case_30_cheapest_and_most_expensive_dishes():
    all_foods = [f for f in client.get("/api/foods").json() if f.get("is_available", True)]
    min_price = min(f["price"] for f in all_foods)
    max_price = max(f["price"] for f in all_foods)

    for q in ("Món nào rẻ nhất?", "Món rẻ nhất của quán", "Món nào giá thấp nhất?"):
        res = client.post("/api/chat", json={"message": q})
        assert res.status_code == 200
        data = res.json()
        assert data["detected_intent"] == "FIND_FOOD"
        assert len(data["referenced_foods"]) > 0
        assert data["referenced_foods"][0]["price"] == min_price
        assert "rẻ nhất" in data["message"].lower()

    for q in ("Món nào đắt nhất?", "Món đắt nhất của quán là gì?", "Món nào giá cao nhất?"):
        res = client.post("/api/chat", json={"message": q})
        assert res.status_code == 200
        data = res.json()
        assert data["detected_intent"] == "FIND_FOOD"
        assert len(data["referenced_foods"]) > 0
        assert data["referenced_foods"][0]["price"] == max_price
        assert "đắt nhất" in data["message"].lower()

    # Constrained superlative: cheapest vegetarian dish
    veg_foods = [f for f in all_foods if f.get("diet_type") in ("VEGETARIAN", "VEGAN") and f.get("item_type") != "DRINK"]
    min_veg_price = min(f["price"] for f in veg_foods)
    res_veg = client.post("/api/chat", json={"message": "Món chay nào rẻ nhất?"})
    assert res_veg.status_code == 200
    d_veg = res_veg.json()
    assert len(d_veg["referenced_foods"]) > 0
    assert d_veg["referenced_foods"][0]["price"] == min_veg_price
    assert all(f["diet_type"] in ("VEGETARIAN", "VEGAN") and f.get("food_style") != "DRINK" for f in d_veg["referenced_foods"])


# 31. Tách thức ăn với đồ uống & kiểm tra tính toàn vẹn nhãn (Chay/Thuần chay/Đồ uống/Tráng miệng)
def test_case_31_food_drink_separation_and_label_integrity():
    all_foods = client.get("/api/foods").json()
    assert len(all_foods) == 56

    # 1. API item_type filtering & DB label integrity
    only_food = client.get("/api/foods?item_type=FOOD").json()
    only_drink = client.get("/api/foods?item_type=DRINK").json()
    assert len(only_drink) == 4
    assert len(only_food) == 52
    assert all(f["food_style"] == "DRINK" and f["category_slug"] == "thuc-uong-tra" for f in only_drink)
    assert all(f["food_style"] != "DRINK" and f["category_slug"] != "thuc-uong-tra" for f in only_food)

    # Desserts must be DESSERT style (not SOUP/DRY/MIXED)
    desserts = [f for f in all_foods if f["category_slug"] == "trang-mieng-che"]
    assert len(desserts) == 3 and all(f["food_style"] == "DESSERT" for f in desserts)

    # Strict vegetarian/vegan ingredient integrity across all 56 items
    animal_meat_seafood = ("thịt", "sườn", "giò heo", "chả lụa", "chả giò", "chả cá", "tôm", "cua", "cá lóc", "mực", "nghêu", "nước mắm", "mắm ruốc")
    egg_dairy = ("trứng", "sữa đặc")
    for f in all_foods:
        ing_str = " ".join(f.get("ingredients", [])).lower()
        if f.get("diet_type") == "VEGAN":
            assert not any(w in ing_str for w in animal_meat_seafood + egg_dairy), f"Invalid VEGAN label on {f['name']}: {ing_str}"
        elif f.get("diet_type") == "VEGETARIAN":
            assert not any(w in ing_str for w in animal_meat_seafood), f"Invalid VEGETARIAN label on {f['name']}: {ing_str}"

    # 2. Food chatbot queries must NEVER return drinks
    for q in (
        "Tìm món ăn dưới 50k",
        "Có món chay nào thanh đạm không",
        "Có món nào không chứa hải sản và đậu phộng không?",
        "Món nào rẻ nhất?",
    ):
        d = client.post("/api/chat", json={"message": q}).json()
        assert len(d["referenced_foods"]) > 0
        assert all(f.get("food_style") != "DRINK" and f.get("category_slug") != "thuc-uong-tra" for f in d["referenced_foods"]), f"Drink leaked into '{q}'"

    # Savory vegetarian recommendation ranks savory vegan dishes first (not chè/drinks)
    d_veg_savory = client.post("/api/chat", json={"message": "Có món chay nào thanh đạm không"}).json()
    assert d_veg_savory["referenced_foods"][0]["diet_type"] == "VEGAN"
    assert d_veg_savory["referenced_foods"][0]["category_slug"] == "am-thuc-chay"

    # 3. Drink queries strictly return drinks, and switching back to food clears DRINK state
    r_d1 = client.post("/api/chat", json={"message": "Nước uống nào rẻ nhất?"}).json()
    assert len(r_d1["referenced_foods"]) > 0
    assert all(f["food_style"] == "DRINK" for f in r_d1["referenced_foods"])
    assert r_d1["referenced_foods"][0]["price"] == 28000

    r_d2 = client.post("/api/chat", json={"message": "Có đồ uống nào không sữa không?"}).json()
    assert len(r_d2["referenced_foods"]) > 0
    assert all(f["food_style"] == "DRINK" and "sữa" not in " ".join(f["ingredients"]).lower() for f in r_d2["referenced_foods"])

    cid = r_d1["conversation_uid"]
    r_d_budget = client.post("/api/chat", json={"conversation_uid": cid, "message": "dưới 30k"}).json()
    assert len(r_d_budget["referenced_foods"]) > 0
    assert all(f["food_style"] == "DRINK" and f["price"] <= 30000 for f in r_d_budget["referenced_foods"])

    r_back_to_food = client.post("/api/chat", json={"conversation_uid": cid, "message": "Tìm món ăn dưới 35k"}).json()
    assert len(r_back_to_food["referenced_foods"]) > 0
    assert all(f["food_style"] != "DRINK" and f["price"] <= 35000 for f in r_back_to_food["referenced_foods"])


# 32. Câu hỏi tự nhiên/ngắn gọn/không chuẩn mẫu & chuyển chủ đề không dính bộ lọc cũ
def test_case_32_casual_imperfect_queries_and_topic_switch():
    # Start with vegetarian filter, then browse menu, ask for bún, price < 80k, then short "muốn phở"
    r0 = client.post("/api/chat", json={"message": "Có món chay không?"}).json()
    cid = r0["conversation_uid"]
    assert all(f["diet_type"] in ("VEGETARIAN", "VEGAN") for f in r0["referenced_foods"])

    r1 = client.post("/api/chat", json={"conversation_uid": cid, "message": "nhà hàng có món gì?"}).json()
    assert r1["detected_intent"] == "ASK_FOOD_CATEGORY"
    assert len(r1["referenced_foods"]) > 0

    r2 = client.post("/api/chat", json={"conversation_uid": cid, "message": "tôi muốn ăn bún"}).json()
    assert r2["detected_intent"] == "FIND_FOOD"
    assert len(r2["referenced_foods"]) > 0
    assert all("bún" in f["name"].lower() for f in r2["referenced_foods"])
    assert any(f["diet_type"] == "NON_VEGETARIAN" for f in r2["referenced_foods"])

    r3 = client.post("/api/chat", json={"conversation_uid": cid, "message": "món nào dưới 80k"}).json()
    assert r3["detected_intent"] == "FIND_FOOD"
    assert len(r3["referenced_foods"]) > 0
    assert all(f["price"] <= 80000 and f["food_style"] != "DRINK" for f in r3["referenced_foods"])

    r4 = client.post("/api/chat", json={"conversation_uid": cid, "message": "muốn phở"}).json()
    assert r4["detected_intent"] == "FIND_FOOD"
    assert len(r4["referenced_foods"]) > 0
    assert all("phở" in f["name"].lower() for f in r4["referenced_foods"])

    # Casual, short, unaccented, and everyday phrasing
    for q in ("phở", "bun", "trưa nay ăn gì", "đói quá", "50k ăn gì"):
        d = client.post("/api/chat", json={"message": q}).json()
        assert d["detected_intent"] in ("FIND_FOOD", "RECOMMEND_FOOD"), f"Unexpected intent for '{q}': {d['detected_intent']}"
        assert len(d["referenced_foods"]) > 0, f"Empty foods for '{q}'"

    r_no_spicy = client.post("/api/chat", json={"message": "đừng cay"}).json()
    assert r_no_spicy["detected_intent"] == "FIND_FOOD"
    assert len(r_no_spicy["referenced_foods"]) > 0
    assert all(f["spicy_level"] == "NONE" for f in r_no_spicy["referenced_foods"])

    r_avoid = client.post("/api/chat", json={"message": "né thịt bò"}).json()
    assert r_avoid["detected_intent"] == "FIND_FOOD"
    assert len(r_avoid["referenced_foods"]) > 0
    assert all("thịt bò" not in " ".join(f["ingredients"]).lower() for f in r_avoid["referenced_foods"])

    r_price = client.post("/api/chat", json={"message": "phở bò mấy tiền"}).json()
    assert r_price["detected_intent"] == "ASK_PRICE"
    assert "55,000" in r_price["message"] or "55.000" in r_price["message"]

    r_ing = client.post("/api/chat", json={"message": "cơm tấm làm từ gì"}).json()
    assert r_ing["detected_intent"] == "ASK_INGREDIENTS"
    assert "sườn heo" in r_ing["message"].lower()

    r_alg = client.post("/api/chat", json={"message": "bún riêu có tôm ko"}).json()
    assert r_alg["detected_intent"] == "ASK_ALLERGENS"


# 33. Tư vấn hội thoại tương tác nhiều lượt tìm ra mục đích, đổi món gợi ý & chọn nhanh theo thứ tự
def test_case_33_conversational_discovery_and_followup():
    import uuid
    headers = {"X-Session-Key": f"test_disc_{uuid.uuid4().hex[:8]}"}

    # Turn 1: Open-ended undecided request triggers guided discovery + dynamic quick replies
    r1 = client.post("/api/chat", json={"message": "Chưa biết ăn gì, tư vấn giúp"}, headers=headers).json()
    cid = r1["conversation_uid"]
    assert len(r1["referenced_foods"]) == 0
    assert "?" in r1["message"]
    assert len(r1["suggested_quick_replies"]) >= 4

    # Turn 2: Occasion/goal cue ("trời lạnh muốn ăn gì ấm bụng") narrows to hot soups + asks spice/budget
    r2 = client.post("/api/chat", json={"conversation_uid": cid, "message": "Trời lạnh muốn ăn gì ấm bụng"}, headers=headers).json()
    assert len(r2["referenced_foods"]) > 0
    assert all(f["food_style"] == "SOUP" and f["temperature"] == "HOT" for f in r2["referenced_foods"])
    first_ids = {f["id"] for f in r2["referenced_foods"]}

    # Turn 3: Asking for alternatives rotates away from previously suggested dishes
    r3 = client.post("/api/chat", json={"conversation_uid": cid, "message": "Đổi món khác"}, headers=headers).json()
    assert len(r3["referenced_foods"]) > 0
    second_ids = {f["id"] for f in r3["referenced_foods"]}
    assert second_ids.isdisjoint(first_ids), f"Expected fresh alternatives, got overlap: {first_ids & second_ids}"

    # Turn 4: Narrowing further with "Không cay nhé" keeps hot soup goal + adds NONE spicy
    r4 = client.post("/api/chat", json={"conversation_uid": cid, "message": "Không cay nhé"}, headers=headers).json()
    assert len(r4["referenced_foods"]) > 0
    assert all(f["food_style"] == "SOUP" and f["spicy_level"] == "NONE" for f in r4["referenced_foods"])
    top_dish_name = r4["referenced_foods"][0]["name"]

    # Turn 5: Ordinal cart action ("Thêm món đầu") adds the top recommended item directly
    r5 = client.post("/api/chat", json={"conversation_uid": cid, "message": "Thêm món đầu"}, headers=headers).json()
    assert r5["detected_intent"] == "ADD_TO_CART"
    assert r5["cart_summary"]["total_items"] == 1
    assert r5["cart_summary"]["items"][0]["name"] == top_dish_name






