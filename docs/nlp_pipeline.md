# TÀI LIỆU KIẾN TRÚC VÀ QUY TRÌNH XỬ LÝ NGÔN NGỮ TỰ NHIÊN (NLP PIPELINE)

**Đồ án:** SmartFood AI — Hệ thống Chatbot Tư vấn Ẩm thực Thông minh  
**Học phần:** Xử lý Ngôn ngữ Tự nhiên (Natural Language Processing)

---

## 1. SƠ ĐỒ KIẾN TRÚC TỔNG THỂ HỆ THỐNG

```mermaid
flowchart TD
    User["Khách hàng / Quản trị viên"] -->|HTTP / React UI| Frontend["Frontend (React + Vite + Tailwind)"]
    Frontend -->|RESTful API / JSON| Backend["Backend (FastAPI Engine)"]
    
    subgraph NLP_Pipeline["Pipeline Xử lý Ngôn ngữ Tự nhiên (NLP Module)"]
        Preprocess["1. Preprocessing (NFC, Currency 50k->50.000đ, Diacritics)"]
        Intent["2. Intent Classifier (TF-IDF + Linear SVM Huber)"]
        NER["3. Hybrid Slot Extractor (Gazetteer + Rule-based + ML)"]
        DST["4. Dialogue State Tracking (Multi-turn Context Accumulator)"]
        Recommender["5. Recommendation Engine (Combo & Budget Optimizer)"]
        RAG["6. RAG Engine (SQL Fact Guardrails + Vector Docs)"]
    end

    Backend --> Preprocess
    Preprocess --> Intent
    Preprocess --> NER
    Intent --> DST
    NER --> DST
    DST --> Recommender
    DST --> RAG
    
    subgraph Data_Storage["Lưu Trữ & Cơ Sở Dữ Liệu"]
        MySQL["MySQL 8 / SQLite Engine (21 Tables Normalized)"]
        ModelsStore["Model Checkpoints (Linear SVM, Joblib)"]
        RAGStore["Tài liệu RAG (Chính sách, FAQ, An toàn dị ứng)"]
    end
    
    RAG --> MySQL
    RAG --> RAGStore
    Intent -.-> ModelsStore
```

---

## 2. QUY TRÌNH XỬ LÝ HỘI THOẠI 9 BƯỚC (RAG & NLP)

1. **Nhận câu thoại từ người dùng:** Nhận chuỗi văn bản tự nhiên bằng tiếng Việt (có thể có dấu, không dấu, viết tắt, từ lóng như `50k`, `ko cay`, `co mon nuoc nao duoi 50k`).
2. **Tiền xử lý văn bản (Text Preprocessing):** Chuẩn hóa Unicode NFC, chuẩn hóa tiền tệ (`50k` $\rightarrow$ `50000 đồng`), sửa từ viết tắt, khôi phục dấu theo ngữ cảnh n-gram ẩm thực.
3. **Phân loại ý định (Intent Classification):** Sử dụng mô hình `Linear SVM` với hàm mất mát `modified_huber` trên đặc trưng TF-IDF để phân loại vào 19 nhãn ý định nghiệp vụ (Accuracy: 100%, Macro F1: 1.0 trên tập kiểm thử độc lập).
4. **Trích xuất thực thể & Khe thông tin (Slot Extraction):** Kết hợp Gazetteer đa tầng (tên 56 món ăn, 48 nguyên liệu), biểu thức chính quy số tiền, và luật phân tích phạm vi phủ định (`không có thịt bò`).
5. **Cập nhật trạng thái hội thoại (Dialogue State Tracking):** Ghi nhớ điều kiện qua nhiều lượt, cộng dồn tiêu chí, cập nhật khi người dùng thay đổi ngân sách hoặc xóa điều kiện lọc ("thôi bỏ giới hạn giá đi").
6. **Xác thực dữ liệu biến động qua SQL:** Tuyệt đối không để AI/LLM tự sinh giá hoặc tồn kho; dữ liệu giá và tình trạng còn món được truy vấn trực tiếp từ bảng cơ sở dữ liệu `foods`.
7. **Truy xuất ngữ nghĩa tài liệu (Vector RAG):** Tìm kiếm nội dung mô tả, quy định dị ứng và chính sách nhà hàng qua mô hình vector TF-IDF/Cosine Similarity.
8. **Sinh câu trả lời (Grounded NLG):** Hoạt động linh hoạt ở 2 chế độ: **Local NLP Mode** (chạy cục bộ không cần internet hay LLM key) hoặc **LLM + RAG Mode** (Gemini/OpenAI) có kiểm chứng dữ kiện.
9. **Kiểm tra an toàn thực phẩm & dị ứng:** Tự động đính kèm cảnh báo nguy cơ nhiễm chéo nếu khách hàng hỏi về dị ứng hoặc món ăn chưa được kiểm chứng 100%.

