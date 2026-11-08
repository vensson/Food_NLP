"""Acceptance Test Suite for FoodBot (Lab 09 Standard).

Run: `python test_foodbot.py`
Verifies:
1. Slot extraction (food_name, quantity, address, notes).
2. Next missing slot tracking.
3. Multi-turn conversation (missing slot filling).
4. One-shot full command to confirming state.
5. Confirmation with 'đồng ý'.
6. Denial with 'không'.
7. Global cancellation at any state with 'hủy'.
8. Out-of-domain queries (weather, geography, general chit-chat).
9. GIF and image queries (polite text-only notice).
10. Menu and price consultations.
"""
from pathlib import Path
import joblib
from foodbot import FoodBot, extract_slots, next_missing_slot


def run_tests():
    print("=" * 70)
    print("   CHẠY BỘ KIỂM THỬ CHẤP NHẬN TOÀN DIỆN CHO FOODBOT")
    print("=" * 70)

    # 1. Test slot extraction
    s1 = extract_slots("Đặt 2 tô phở bò không hành giao tới KTX khu B")
    assert s1.get('food_name') == 'Phở Bò'
    assert s1.get('quantity') == 2
    assert 'KTX khu B' in s1.get('address', '')
    assert s1.get('notes') == 'không hành'
    print("[PASS] Test 1: Trích xuất slot đầy đủ (món, số lượng, địa chỉ, ghi chú)")

    s2 = extract_slots("Cho tôi 1 bún bò huế đến 12 Lê Duẩn")
    assert s2.get('food_name') == 'Bún Bò Huế'
    assert s2.get('quantity') == 1
    assert '12 Lê Duẩn' in s2.get('address', '')
    print("[PASS] Test 2: Trích xuất đơn giản từ câu nói tự nhiên")

    # 2. Test next missing slot logic
    assert next_missing_slot({'food_name': None, 'quantity': None, 'address': None}) == 'food_name'
    assert next_missing_slot({'food_name': 'Phở bò', 'quantity': None, 'address': None}) == 'quantity'
    assert next_missing_slot({'food_name': 'Phở bò', 'quantity': 2, 'address': None}) == 'address'
    assert next_missing_slot({'food_name': 'Phở bò', 'quantity': 2, 'address': 'KTX'}) is None
    print("[PASS] Test 3: Trạng thái và thứ tự gom slot còn thiếu (food_name -> quantity -> address)")

    # Load model
    model_path = Path(__file__).with_name("intent_model.joblib")
    if not model_path.exists():
        raise SystemExit("Thiếu intent_model.joblib. Hãy chạy python train_foodbot.py trước.")
    model = joblib.load(model_path)
    bot = FoodBot(model)

    # 3. Test Multi-turn slot filling (Happy path)
    r1 = bot.respond("Tôi muốn đặt đồ ăn")
    assert "món" in r1.lower()
    assert bot.state == 'collecting'
    assert bot.expected_slot == 'food_name'

    r2 = bot.respond("Phở bò tái nạm")
    assert "số lượng" in r2.lower()
    assert bot.state == 'collecting'
    assert bot.expected_slot == 'quantity'

    r3 = bot.respond("2 tô không hành")
    assert "địa chỉ" in r3.lower()
    assert bot.state == 'collecting'
    assert bot.expected_slot == 'address'

    r4 = bot.respond("KTX khu B")
    assert "xác nhận" in r4.lower()
    assert bot.state == 'confirming'

    r5 = bot.respond("đồng ý")
    assert "thành công" in r5.lower()
    assert bot.state == 'idle'
    print("[PASS] Test 4: Hội thoại nhiều lượt gom slot từng bước (Multi-turn Slot Filling)")

    # 4. Test One-shot booking
    r_one = bot.respond("Đặt 1 phần cơm tấm sườn bì chả giao tới phòng 302")
    assert "xác nhận" in r_one.lower()
    assert bot.state == 'confirming'
    r_deny = bot.respond("không")
    assert "đã hủy" in r_deny.lower()
    assert bot.state == 'idle'
    print("[PASS] Test 5: Đặt món một câu đầy đủ (One-shot) và từ chối ở bước xác nhận")

    # 5. Test Cancellation in collecting state
    bot.respond("Đặt món")
    assert bot.state == 'collecting'
    r_cancel = bot.respond("thôi hủy đi")
    assert "đã hủy" in r_cancel.lower()
    assert bot.state == 'idle'
    print("[PASS] Test 6: Hủy yêu cầu bất cứ lúc nào khi đang gom slot")

    # 6. Test Out-of-Domain questions
    r_weather = bot.respond("Thời tiết hôm nay thế nào")
    assert "trợ lý ẩm thực" in r_weather.lower() or "menu" in r_weather.lower()
    assert bot.state == 'idle'

    r_capital = bot.respond("Thủ đô của nước Pháp là gì")
    assert "chưa hiểu" in r_capital.lower() or "thực đơn" in r_capital.lower()
    print("[PASS] Test 7: Nhận diện và xử lý lịch sự các câu hỏi ngoài phạm vi (OOD/Fallback)")

    # 7. Test GIF and Image requests
    r_gif1 = bot.respond("Gửi cho tôi cái gif mèo hài")
    assert "văn bản" in r_gif1.lower() or "gif" in r_gif1.lower()

    r_gif2 = bot.respond("[gif]")
    assert "văn bản" in r_gif2.lower() or "gif" in r_gif2.lower()
    print("[PASS] Test 8: Xử lý thông minh khi người dùng gửi [gif] hoặc đòi xem ảnh")

    # 8. Test Menu and Price lookup
    r_menu = bot.respond("Cho tôi xem menu quán")
    assert "phở" in r_menu.lower() or "thực đơn" in r_menu.lower()

    r_price = bot.respond("Phở bò bao nhiêu tiền")
    assert "đồng" in r_price.lower() or "giá" in r_price.lower()
    print("[PASS] Test 9: Tra cứu thực đơn và hỏi giá món ăn")

    print("=" * 70)
    print("TẤT CẢ TEST CASES ĐÃ PASS 100%! BỘ MÔ HÌNH VÀ STATE MACHINE ĐẠT CHUẨN XUẤT SẮC!")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()

