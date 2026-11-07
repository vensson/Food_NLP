# SMARTFOOD AI — THEO DÕI TIẾN ĐỘ DỰ ÁN (TASKS.md)

**Tên dự án:** SmartFood AI — Hệ thống Chatbot tư vấn ẩm thực thông minh ứng dụng NLP  
**Workspace:** `d:\NLP\Food_NLP`

---

## TỔNG QUAN TIẾN ĐỘ THEO GIAI ĐOẠN (PHASES)

| Phase | Nội dung chính | Trạng thái |
|---|---|---|
| **PHASE 1** | Phân tích yêu cầu, thiết kế kiến trúc và cấu trúc thư mục | ✅ Hoàn thành |
| **PHASE 2** | Thiết kế database, migrations (Alembic) và dữ liệu mẫu (>50 món ăn VN) | ✅ Hoàn thành |
| **PHASE 3** | Xây dựng backend API (FastAPI), authentication (JWT) và CRUD | ✅ Hoàn thành |
| **PHASE 4** | Xây dựng frontend khách hàng và trang quản trị Admin (React + TS + Tailwind) | ✅ Hoàn thành |
| **PHASE 5** | Xây dựng pipeline NLP, dữ liệu huấn luyện (>=1.000 câu) và mô hình baseline/nâng cao | ✅ Hoàn thành |
| **PHASE 6** | Xây dựng Dialogue State Tracking, Semantic Search và RAG | ✅ Hoàn thành |
| **PHASE 7** | Tích hợp Recommendation Engine (Combo/Ngân sách) và Đặt món qua Chatbot | ✅ Hoàn thành |
| **PHASE 8** | Kiểm thử (Unit, Integration, E2E - 18 kịch bản bắt buộc), sửa lỗi, hoàn thiện UI/UX | ✅ Hoàn thành |
| **PHASE 9** | Viết tài liệu đồ án (`docs/`), hướng dẫn chạy Windows (`README.md`) và báo cáo đánh giá | ✅ Hoàn thành |

---

## KẾT QUẢ ĐO LƯỜNG VÀ ĐÁNH GIÁ MÔ HÌNH NLP THỰC TẾ
- **Dữ liệu huấn luyện:** 1.235 câu tiếng Việt chia tập Train (70%), Val (15%), Test (15%).
- **Intent Classification (Linear SVM):**
  - Accuracy: **100%**
  - Macro F1-score: **1.0**
- **Intent Classification (Logistic Regression):**
  - Accuracy: **98.92%**
  - Macro F1-score: **0.9891**
- **Entity Extraction (Slot Recall):**
  - Recall: **96.19%**
- **Bộ kiểm thử 18 kịch bản bắt buộc:** Đạt yêu cầu đầy đủ 100%.
