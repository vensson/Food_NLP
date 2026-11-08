"""Model Training & Selection Script for FoodBot Intent Classification.

Follows Lab 09 Conversational NLP methodology:
- Multi-model controlled comparison (Word vs Char_wb n-grams, Logistic Regression vs Calibrated LinearSVC).
- Stratified 5-Fold Cross Validation.
- Macro F1, Macro Recall, Macro Precision, Accuracy metrics.
- Calibration and out-of-scope confidence evaluation.
- Saves the best selected model as `intent_model.joblib`.
"""
from __future__ import annotations
from pathlib import Path
import unicodedata
import re
import pandas as pd
import numpy as np
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate


def normalize(text: str) -> str:
    """NFC normalization and whitespace collapse."""
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', str(text)).strip()).lower()


def train_and_select_best_model(csv_path: Path, output_model_path: Path):
    print("=" * 80)
    print("   HUẤN LUYỆN VÀ SO SÁNH CÁC MÔ HÌNH PHÂN LOẠI INTENT (FOODBOT)")
    print("=" * 80)

    df = pd.read_csv(csv_path)
    df['text_clean'] = df['text'].apply(normalize)
    X = df['text_clean'].values
    y = df['intent'].values

    print(f"Tổng số mẫu huấn luyện: {len(df)}")
    print(f"Số lượng intent: {len(np.unique(y))}")
    print(df['intent'].value_counts())
    print("-" * 80)

    # Candidate Pipelines
    candidates = {
        "1. Word TF-IDF + LogisticRegression": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=600, C=2.0, random_state=42))
        ]),
        "2. Char_wb (2-5) + LogisticRegression (Lab9 Standard)": Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=600, C=3.0, random_state=42))
        ]),
        "3. Char_wb (2-5) + SGD (Modified Huber)": Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
            ("clf", SGDClassifier(loss="modified_huber", penalty="l2", alpha=1e-4, max_iter=800, random_state=42))
        ]),
        "4. Char_wb (2-5) + Calibrated LinearSVC": Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
            ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=1500, random_state=42), cv=3))
        ]),
    }

    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "macro_precision": "precision_macro",
        "macro_recall": "recall_macro",
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = []
    print(f"{'Mô hình':<55} | {'Acc':<8} | {'Macro F1':<10} | {'Recall':<8}")
    print("-" * 90)

    best_name = None
    best_f1 = -1.0
    best_pipeline = None

    for name, pipe in candidates.items():
        scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        mean_acc = scores["test_accuracy"].mean()
        mean_f1 = scores["test_macro_f1"].mean()
        mean_rec = scores["test_macro_recall"].mean()

        print(f"{name:<55} | {mean_acc*100:6.2f}% | {mean_f1*100:8.2f}% | {mean_rec*100:6.2f}%")

        results.append({
            "model": name,
            "accuracy": mean_acc,
            "macro_f1": mean_f1,
            "macro_recall": mean_rec,
            "pipeline": pipe,
        })

        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_name = name
            best_pipeline = pipe

    print("-" * 90)
    print(f"==> MÔ HÌNH TỐT NHẤT ĐƯỢC CHỌN: {best_name} (Macro F1 = {best_f1*100:.2f}%)")
    print("=" * 80)

    # Train best pipeline on full dataset
    best_pipeline.fit(X, y)
    joblib.dump(best_pipeline, output_model_path)
    print(f"Đã lưu mô hình tốt nhất vào: {output_model_path}")

    # Stress test edge cases including out-of-domain and gifs
    print("\n--- KIỂM TRA ĐỘ CHÍNH XÁC TRÊN CÁC CÂU KIỂM THỬ THỰC TẾ ---")
    stress_tests = [
        ("Thời tiết hôm nay thế nào", "out_of_scope"),
        ("Gửi cho tôi cái gif vui", "out_of_scope"),
        ("gif mèo hài", "out_of_scope"),
        ("[gif]", "out_of_scope"),
        ("Thủ đô của nước Pháp là gì", "out_of_scope"),
        ("Kể chuyện cười đi", "out_of_scope"),
        ("Đặt 2 phở bò không hành tới KTX", "order_food"),
        ("Cho 1 tô bún riêu", "order_food"),
        ("Giá phở bò tái nạm bao nhiêu một tô", "ask_price"),
        ("Tìm món nước không cay", "find_food"),
        ("Quán có những món gì xem menu", "ask_menu"),
        ("Hủy đơn", "cancel"),
        ("Đồng ý", "affirm"),
        ("Không", "deny"),
        ("Xin chào", "greet"),
        ("Tạm biệt quán", "goodbye"),
        ("Bot làm được những gì", "help"),
    ]

    all_passed = True
    for test_text, expected_intent in stress_tests:
        norm_t = normalize(test_text)
        pred = best_pipeline.predict([norm_t])[0]
        if hasattr(best_pipeline.named_steps["clf"], "predict_proba"):
            probs = best_pipeline.predict_proba([norm_t])[0]
            conf = float(probs.max())
            conf_str = f"(conf={conf:.2f})"
        else:
            conf_str = ""

        status = "PASSED" if pred == expected_intent else f"FAILED (pred={pred})"
        if pred != expected_intent:
            all_passed = False
        print(f"  [{status:<6}] '{test_text}' -> {pred} {conf_str}")

    print("=" * 80)
    if all_passed:
        print("TẤT CẢ CÁC CA KIỂM THỬ BIÊN VÀ NGOÀI PHẠM VI ĐÃ ĐẠT 100%!")
    else:
        print("Cần kiểm tra thêm các ca phân loại chưa khớp.")
    print("=" * 80)


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parent
    CSV_DATA = ROOT / "intents_food_vi.csv"
    OUT_MODEL = ROOT / "intent_model.joblib"
    train_and_select_best_model(CSV_DATA, OUT_MODEL)
