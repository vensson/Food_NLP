import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
from nlp.preprocessing.normalizer import VietnameseTextPreprocessor

def test_inference():
    svm_data = joblib.load("models/intent_baseline_svm.joblib")
    pipeline = svm_data["pipeline"]

    test_sentences = [
        "Tìm cho tôi món nước không cay dưới 60k",
        "Phở bò tái nạm bao nhiêu tiền một tô",
        "Tôi bị dị ứng đậu phộng món này có ăn được không",
        "Gợi ý combo cho 3 người tầm 200k",
        "Cho tôi 2 phở bò và 1 trà đào",
        "Bỏ một phở bò",
        "Chốt đơn giúp mình",
        "Quán mở cửa đến mấy giờ",
        "Thời tiết hôm nay thế nào"
    ]

    print("=== KẾT QUẢ DỰ ĐOÁN TỪ MODEL ĐÃ HUẤN LUYỆN THỰC TẾ ===")
    for s in test_sentences:
        prep = VietnameseTextPreprocessor.preprocess(s)
        pred = pipeline.predict([prep.normalized_text])[0]
        print(f"• Câu: \"{s}\"\n  -> Ý định nhận diện: {pred}\n")

if __name__ == "__main__":
    test_inference()
