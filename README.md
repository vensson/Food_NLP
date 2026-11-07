# HƯỚNG DẪN CÀI ĐẶT VÀ KHỞI CHẠY HỆ THỐNG SMARTFOOD AI (WINDOWS)

**Dự án:** SmartFood AI — Hệ thống Chatbot tư vấn ẩm thực thông minh ứng dụng NLP  
**Môi trường thử nghiệm:** Windows 10/11, Python 3.11+, Node.js v20+

---

## 1. YÊU CẦU MÔI TRƯỜNG

1. **Python:** 3.11 hoặc 3.12+ (đã kiểm tra thành công với Python 3.13)
2. **Node.js:** v18+ hoặc v20+
3. **Database:** MySQL 8.0 (hoặc tự động fallback sang SQLite local `smartfood.db` nếu chưa bật MySQL)

---

## 2. HƯỚNG DẪN CÀI ĐẶT TỪNG BƯỚC

### Bước 1: Mở Terminal tại thư mục gốc của dự án
```powershell
cd d:\NLP\Food_NLP
```

### Bước 2: Kích hoạt môi trường ảo Python
```powershell
.\.venv\Scripts\Activate.ps1
```

### Bước 3: Cài đặt dependencies Backend & NLP
```powershell
pip install -r requirements.txt
```

### Bước 4: Cấu hình biến môi trường
File `.env` đã được khởi tạo sẵn từ `.env.example`. Quý thầy cô và các bạn có thể kiểm tra:
- `AI_MODE`: "auto" (Tự động kích hoạt Local NLP Mode nếu không có API key, hoặc LLM + RAG Mode nếu có API key)
- `GEMINI_API_KEY`: Tuỳ chọn (để trống hệ thống vẫn chạy đầy đủ 100% chức năng bằng Local NLP Mode)

### Bước 5: Chạy Migrations và Nạp Dữ Liệu Mẫu (56 món ăn Việt Nam)
```powershell
python scripts/seed_db.py
```

### Bước 6: Huấn luyện và Đánh giá Mô hình NLP
```powershell
python scripts/train_nlp.py
```
*Kết quả đánh giá F1, Accuracy, Precision, Recall sẽ được ghi vào `models/evaluation_metrics.json`.*

### Bước 7: Khởi chạy Backend Server (FastAPI)
```powershell
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
- Swagger API Docs: [http://localhost:8000/docs](http://localhost:8000/docs)
- API Health Check: [http://localhost:8000/api/health](http://localhost:8000/api/health)

### Bước 8: Khởi chạy Giao diện Frontend (React + Vite)
Mở một cửa sổ PowerShell mới:
```powershell
cd d:\NLP\Food_NLP\frontend
npm run dev
```
- Truy cập Website: [http://localhost:5173](http://localhost:5173)

---

## 3. TÀI KHOẢN TRẢI NGHIỆM DEMO

- **Tài khoản Quản trị viên (Admin):**
  - Email: `admin@smartfood.vn`
  - Mật khẩu: `Admin@123456`
  - Quyền hạn: Xem Dashboard thống kê ý định, quản lý món ăn, bật/tắt còn hàng, xem đơn hàng, xem báo cáo NLP.

- **Tài khoản Khách hàng (Customer):**
  - Email: `khachhang@smartfood.vn`
  - Mật khẩu: `Khach@123456`

---

## 4. CHẠY BỘ KIỂM THỬ TỰ ĐỘNG (18 KỊCH BẢN BẮT BUỘC)
```powershell
python -m pytest tests/test_scenarios.py -v
```
Bao phủ toàn bộ 18 kịch bản nghiệp vụ: hỏi giá, tìm món dưới 50k, món nước không cay, món chay, phủ định nguyên liệu ("không có thịt bò"), hội thoại nhiều lượt, thay đổi ngân sách, xóa điều kiện lọc, hỏi món hết hàng, đặt món qua chatbot, kiểm tra bảo mật phân quyền RBAC.

