"""Interactive CLI Chat for FoodBot (Lab 09 Standard).

Run: `python chat_cli.py`
Type 'thoát', 'exit', or 'quit' to end session.
"""
from pathlib import Path
import joblib
from foodbot import FoodBot, predict_intent

MODEL_PATH = Path(__file__).with_name("intent_model.joblib")
if not MODEL_PATH.exists():
    raise SystemExit("Thiếu intent_model.joblib. Hãy chạy python train_foodbot.py trước.")

bot = FoodBot(joblib.load(MODEL_PATH))

print("=" * 68)
print("   FOODBOT — TRỢ LÝ ẨM THỰC THÔNG MINH (CLI INTERACTIVE DEMO)")
print("   (Chuẩn kiến trúc Lab 09: TF-IDF + Logistic Regression + FSM)")
print("=" * 68)
print("💡 Gợi ý trải nghiệm:")
print("  • Đặt món: 'Đặt 2 tô phở bò không hành tới KTX' hoặc 'Đặt món'")
print("  • Xem thực đơn: 'Xem menu quán'")
print("  • Hỏi giá: 'Phở bò giá bao nhiêu'")
print("  • Tìm món: 'Tìm món nước không cay dưới 50k'")
print("  • Hủy bỏ: 'Hủy đơn'")
print("  • Gõ 'thoát' để kết thúc chương trình.")
print("-" * 68)
print("Bot: Xin chào bạn! Mình là FoodBot. Bạn muốn xem menu hay đặt món gì ạ?")

while True:
    try:
        msg = input("\nBạn: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nBot: Cảm ơn bạn và hẹn gặp lại!")
        break

    if not msg:
        continue

    if msg.lower() in {"thoát", "exit", "quit"}:
        print("Bot: Cảm ơn bạn đã ghé thăm FoodBot. Chúc bạn một ngày tốt lành!")
        break

    # Debug info: intent and state
    intent, conf = predict_intent(bot.intent_model, msg)
    print(f"  [Debug: Intent={intent} (conf={conf:.2f}) | State={bot.state.upper()} | ExpectedSlot={bot.expected_slot}]")

    reply = bot.respond(msg)
    print(f"Bot: {reply}")

