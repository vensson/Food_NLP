# Thống kê Toàn bộ Hệ thống SmartFood AI (Tích hợp Rasa 3.6)

Tài liệu tổng hợp cấu trúc dự án, mô hình đã huấn luyện, dữ liệu, cơ sở dữ liệu, kết quả đánh giá và hướng dẫn chạy toàn bộ hệ thống sau khi tích hợp **Rasa Open Source 3.6.20**.

---

## 1. Kiến trúc & Môi trường thực thi

Hệ thống chạy theo kiến trúc tách 2 môi trường Python để đảm bảo tương thích thư viện:

| Thành phần | Môi trường | Phiên bản / Thư viện chính | Cổng mặc định |
|---|---|---|---|
| **Rasa Action Server** | `.venv_rasa` (Python `3.10.22`) | `rasa-sdk==3.6.2`, `sqlite3`, `nlp/` | `5055` |
| **Rasa NLU & Core Server** | `.venv_rasa` (Python `3.10.22`) | `rasa==3.6.20` (`DIETClassifier`, `TEDPolicy`, `RulePolicy`) | `5005` |
| **FastAPI Backend** | `.venv` (Python `3.12.14`) | `fastapi==0.162.1`, `SQLAlchemy==2.1.8`, `httpx` | `8000` |
| **React Frontend** | Node / Vite | React + TypeScript (`frontend/src/api/client.ts`) | `5173` |

* **Luồng hoạt động:** Frontend (`5173`) → FastAPI `POST /api/chat` (`8000`) → Rasa REST Webhook (`5005`) → Rasa Action Server (`5055`) → `smartfood.db` & `nlp/engine/culinary_orchestrator.py`.
* **Chế độ dự phòng (`USE_RASA=auto`):** Nếu Rasa Server (`5005`) chưa bật, `ChatbotService` tự động xử lý bằng pipeline cục bộ (`intent_baseline_svm.joblib` + `culinary_orchestrator.py`).

---

## 2. Thống kê Dữ liệu & Cơ sở dữ liệu

### 2.1. Tập dữ liệu NLP (`datasets/` & `rasa_bot/data/`)
| File | Số lượng | Ghi chú |
|---|---|---|
| [datasets/train.json](file:///Users/sy/Documents/NLP/cuoiki/datasets/train.json) | `864` mẫu | Tập huấn luyện gốc (19 intents) |
| [datasets/val.json](file:///Users/sy/Documents/NLP/cuoiki/datasets/val.json) | `185` mẫu | Tập validation gốc |
| [datasets/test.json](file:///Users/sy/Documents/NLP/cuoiki/datasets/test.json) | `186` mẫu | Tập kiểm thử gốc (tổng 3 tập = `1,235` mẫu) |
| [rasa_bot/data/nlu.yml](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/data/nlu.yml) | `566` câu mẫu NLU | Gộp từ train/val + các câu 6 nhóm test, cực trị giá, xóa bộ lọc + lookup `food_name` & regex `max_price` |
| [rasa_bot/tests/test_nlu.yml](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/tests/test_nlu.yml) | `186` câu test (`149` mẫu đánh giá intent) | Chuyển đổi từ `datasets/test.json` cho `rasa test nlu` |

### 2.2. Dữ liệu trong SQLite (`smartfood.db`)
| Bảng | Số bản ghi | Mô tả |
|---|---|---|
| `foods` | `56` | Món ăn, nước uống, lẩu, chè, món chay/mặn |
| `food_categories` | `8` | Danh mục thực đơn |
| `ingredients` | `48` | Nguyên liệu chi tiết |
| `allergens` | `8` | Nhóm chất gây dị ứng |
| `rag_documents` | `6` | Tài liệu chính sách, giờ mở cửa, an toàn dị ứng |

---

## 3. Thống kê Mô hình & Kết quả Đánh giá

### 3.1. Mô hình Rasa (`rasa_bot/models/smartfood_rasa.tar.gz` — `30.96 MB`)
* **Pipeline NLU** ([rasa_bot/config.yml](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/config.yml)): `WhitespaceTokenizer` → `RegexFeaturizer` → `LexicalSyntacticFeaturizer` → `CountVectorsFeaturizer` (word 1–2 gram & char_wb 2–5 gram) → `DIETClassifier` (`80` epochs) → `EntitySynonymMapper` → `FallbackClassifier` (`threshold: 0.30`).
* **Policies Core:** `MemoizationPolicy` + `RulePolicy` + `TEDPolicy` (`max_history: 5`, `60` epochs).
* **Kết quả `rasa test nlu`** ([rasa_bot/results/intent_report.json](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/results/intent_report.json)):
  * **Accuracy:** `1.0` (`149/149` mẫu)
  * **Macro Precision / Recall / F1:** `1.0` / `1.0` / `1.0`
  * Biểu đồ đánh giá: [intent_confusion_matrix.png](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/results/intent_confusion_matrix.png), [intent_histogram.png](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/results/intent_histogram.png).

### 3.2. Mô hình Scikit-learn dự phòng (`models/evaluation_metrics.json`)
| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| `baseline_svm` (`SGDClassifier modified_huber`) | `1.0` | `1.0` | `1.0` | `1.0` |
| `baseline_logreg` (`LogisticRegression`) | `0.9785` | `0.986` | `0.9778` | `0.9795` |

* **Rule-based Entity Extraction** (đánh giá trên `test.json`): `Precision = 0.3556`, `Recall = 0.9619`, `F1 = 0.5193`.

### 3.3. Trạng thái kiểm thử (`tests/test_scenarios.py` — 26 test cases)
* **Local NLP Mode (`.venv/bin/pytest -v`):** **26/26 passed** (bao gồm 6 nhóm test đối kháng, ngữ cảnh nhiều lượt, giỏ hàng nhiều biến thể, món đắt nhất/rẻ nhất, trên/dưới 100k).
* **Live Rasa Mode (`USE_RASA=true .venv/bin/pytest -v`):** Trước khi thêm mẫu xóa bộ lọc đạt **25/26 passed** (rớt duy nhất câu Turn 4 `"Thôi bỏ giới hạn giá đi"`). Đã bổ sung 6 câu xóa bộ lọc vào `nlu.yml` và train lại `smartfood_rasa.tar.gz` — bạn chạy lại `USE_RASA=true .venv/bin/pytest -v` sau khi bật stack Rasa để xác nhận trực tiếp 26/26 trên máy.

---

## 4. Danh sách File đã tạo / sửa / xóa

### Tạo mới
* **Rasa project (`rasa_bot/`):** [config.yml](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/config.yml), [domain.yml](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/domain.yml), [credentials.yml](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/credentials.yml), [endpoints.yml](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/endpoints.yml), [nlu.yml](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/data/nlu.yml), [rules.yml](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/data/rules.yml), [stories.yml](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/data/stories.yml), [actions.py](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/actions/actions.py), [smartfood_rasa.tar.gz](file:///Users/sy/Documents/NLP/cuoiki/rasa_bot/models/smartfood_rasa.tar.gz).
* **Logic dùng chung & Script:** [culinary_orchestrator.py](file:///Users/sy/Documents/NLP/cuoiki/nlp/engine/culinary_orchestrator.py), [export_rasa_nlu.py](file:///Users/sy/Documents/NLP/cuoiki/scripts/export_rasa_nlu.py), [start_rasa_stack.sh](file:///Users/sy/Documents/NLP/cuoiki/start_rasa_stack.sh), và file thống kê này (`THONG_KE_TOAN_BO_HE_THONG.md`).

### Chỉnh sửa chính
* [chatbot_service.py](file:///Users/sy/Documents/NLP/cuoiki/backend/app/services/chatbot_service.py) — Tích hợp `_try_rasa_webhook()` gọi sang Rasa (`5005`) và tái sử dụng `culinary_orchestrator.py`.
* [config.py](file:///Users/sy/Documents/NLP/cuoiki/backend/app/core/config.py) — Bổ sung `USE_RASA` và `RASA_SERVER_URL`.
* [classifier.py](file:///Users/sy/Documents/NLP/cuoiki/nlp/intent_classification/classifier.py), [rule_extractor.py](file:///Users/sy/Documents/NLP/cuoiki/nlp/entity_extraction/rule_extractor.py), [dialogue_state.py](file:///Users/sy/Documents/NLP/cuoiki/nlp/dialogue_manager/dialogue_state.py), [recommender.py](file:///Users/sy/Documents/NLP/cuoiki/nlp/recommendation/recommender.py), [rag_pipeline.py](file:///Users/sy/Documents/NLP/cuoiki/nlp/rag/rag_pipeline.py), [test_scenarios.py](file:///Users/sy/Documents/NLP/cuoiki/tests/test_scenarios.py), [.gitignore](file:///Users/sy/Documents/NLP/cuoiki/.gitignore).

### Đã xóa (theo lựa chọn của bạn)
* `BAO_CAO_HUAN_LUYEN_VA_KIEM_THU_NLP.md`
* `BAO_CAO_CUOI_KY_NLP.md`
* *(Giữ lại: [README.md](file:///Users/sy/Documents/NLP/cuoiki/README.md), [TASKS.md](file:///Users/sy/Documents/NLP/cuoiki/TASKS.md), [docs/nlp_pipeline.md](file:///Users/sy/Documents/NLP/cuoiki/docs/nlp_pipeline.md))*

---

## 5. Cách tự chạy & tự test trên máy

### Bước 1: Dọn các cổng cũ (nếu trước đó còn chạy ngầm `5005`, `5055`, `8000`)
```bash
kill -9 $(lsof -ti :5005 -ti :5055 -ti :8000) 2>/dev/null || true
```

### Bước 2: Chạy toàn bộ Backend + Rasa Action Server + Rasa Server
```bash
cd /Users/sy/Documents/NLP/cuoiki
./start_rasa_stack.sh
```
*(Đợi khoảng ~40 giây để Rasa nạp `smartfood_rasa.tar.gz` xong ở cổng `5005`.)*

### Bước 3: Chạy Frontend (mở terminal thứ 2)
```bash
cd /Users/sy/Documents/NLP/cuoiki/frontend
npm run dev
```
Sau đó mở `http://localhost:5173` để test giao diện web, hoặc chạy bộ test tự động qua Rasa ở terminal mới:
```bash
cd /Users/sy/Documents/NLP/cuoiki
USE_RASA=true .venv/bin/pytest -v
```
