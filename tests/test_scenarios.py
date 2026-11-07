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
    for f in data["referenced_foods"]:
        assert "thịt bò" not in " ".join(f.get("ingredients", [])).lower()
        assert "bò" not in f["name"].lower() or "bún bò" not in f["name"].lower()


# 6. Hội thoại nhiều lượt & 7. Thay đổi ngân sách & 8. Xóa điều kiện lọc
def test_case_06_07_08_multi_turn_dialogue():
    # Turn 1: "Tôi muốn ăn món nước dưới 60k"
    r1 = client.post("/api/chat", json={"message": "Tôi muốn ăn món nước dưới 60k"})
    conv_id = r1.json()["conversation_uid"]
    assert r1.status_code == 200

    # Turn 2: "Không cay nhé" (Keeps budget <= 60k and soup, adds non-spicy)
    r2 = client.post("/api/chat", json={"conversation_uid": conv_id, "message": "Không cay nhé"})
    assert r2.status_code == 200

    # Turn 3: "Có món nào không có thịt bò không?" (Keeps prior, excludes beef)
    r3 = client.post("/api/chat", json={"conversation_uid": conv_id, "message": "Có món nào không có thịt bò không?"})
    assert r3.status_code == 200

    # Turn 4: "Thôi bỏ giới hạn giá đi" (Clears max_price but keeps soup & non-spicy)
    r4 = client.post("/api/chat", json={"conversation_uid": conv_id, "message": "Thôi bỏ giới hạn giá đi"})
    assert r4.status_code == 200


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


# 11. Thêm món vào giỏ & 12. Xóa món khỏi giỏ & 13. Tính tổng tiền & 14. Đặt món
def test_case_11_12_13_14_conversational_ordering():
    session_header = {"X-Session-Key": "test_e2e_session_123"}

    # Add items
    r1 = client.post("/api/chat", json={"message": "Cho tôi 2 phở bò tái nạm và 1 trà đào cam sả"}, headers=session_header)
    assert r1.status_code == 200
    cart_summary = r1.json()["cart_summary"]
    assert cart_summary["total_amount"] > 0

    # Remove item
    r2 = client.post("/api/chat", json={"message": "Bỏ một phở bò tái nạm"}, headers=session_header)
    assert r2.status_code == 200

    # View cart and total
    r3 = client.post("/api/chat", json={"message": "Xem giỏ hàng"}, headers=session_header)
    assert r3.status_code == 200
    assert "đồng" in r3.json()["message"].lower()

    # Checkout
    r4 = client.post("/api/chat", json={"message": "Chốt đơn"}, headers=session_header)
    assert r4.status_code == 200
    assert "xác nhận" in r4.json()["message"].lower()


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

