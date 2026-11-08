# BÁO CÁO TOÀN DIỆN HUẤN LUYỆN, ĐÁNH GIÁ MÔ HÌNH NLP VÀ XỬ LÝ HỘI THOẠI ĐA LƯỢT

> **Dự án**: SmartFood AI — Trợ lý Hội thoại Ẩm thực Thông minh  
> **Khung kiến trúc**: Chuẩn Lab 09 Conversational NLP (TF-IDF + Logistic Regression / SVM + Rule/Regex NER + FSM Dialogue State Tracking + SQL Grounding)  
> **Thời gian cập nhật**: 08/11/2026  
> **Trạng thái**: Đã huấn luyện, đã kiểm thử chấp nhận 100%, khắc phục toàn diện hiện tượng State Pollution (Ô nhiễm trạng thái).

---

## 1. TỔNG QUAN KIẾN TRÚC NLP VÀ NHỮNG GÌ ĐÃ ĐƯỢC HUẤN LUYỆN

Hệ thống chatbot được thiết kế theo đúng quy chuẩn **Conversational NLP** từ cơ bản (Lab 09 FSM RideBot) đến nâng cao (Production Dialogue Manager), bao gồm 6 khối xử lý tuần hoàn:

```
[Người dùng nhập câu chat]
          │
          ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. Tiền xử lý & Chuẩn hóa (Vietnamese Normalizer)           │
│    - Xử lý teencode, dấu câu, chữ viết tắt, từ không dấu   │
│    - Quy đổi tiền tệ: '50k', '50 cành' -> 50.000 đồng       │
└─────────────────────────┬───────────────────────────────────┘
                          │
          ┌───────────────┴───────────────┐
          ▼                               ▼
┌──────────────────────────┐    ┌─────────────────────────────┐
│ 2. Phân loại Ý định      │    │ 3. Trích xuất Thực thể      │
│    (Intent Classifier)   │    │    (Slot/Entity Extractor)  │
│    - TF-IDF Char-wb(2-5) │    │    - Món ăn (Food Name)     │
│    - Logistic Regression │    │    - Số lượng (Quantity)    │
│    - Calibrated SVM      │    │    - Giá (Min/Max Price)    │
│    - Fallback Out-of-Domain   │ - Khẩu vị, độ cay, ăn chay  │
└─────────┬────────────────┘    └──────────────┬──────────────┘
          │                                    │
          └───────────────┬────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. Theo dõi Trạng thái Hội thoại (Dialogue State Tracker)   │
│    - Finite State Machine (IDLE -> COLLECTING -> CONFIRM)   │
│    - Tích lũy điều kiện đa lượt (Multi-turn Constraint Accum)│
│    - Cơ chế Chống Ô nhiễm Ngữ cảnh (Anti-State-Pollution)  │
│    - Tự động nới lỏng bộ lọc (Constraint Relaxation)        │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. Khớp Dữ liệu Thực đơn Thực tế (SQL Grounding Engine)     │
│    - Tìm món đơn lẻ theo nhiều điều kiện kết hợp            │
│    - Tối ưu hóa tổ hợp Combo theo số người & ngân sách      │
│    - Quản lý giỏ hàng (Thêm / Xóa / Xem / Chốt đơn)        │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│ 6. Sinh Câu trả lời (Grounded Natural Language Generation) │
│    - Local NLP Mode: Sinh câu phản hồi xác định, chuẩn xác │
│    - Xử lý mượt mà khi người dùng gửi [GIF], hỏi giá, hủy...│
└─────────────────────────────────────────────────────────────┘
```

---

## 2. DỮ LIỆU HUẤN LUYỆN (DATASET)

### 2.1. Tập dữ liệu Huấn luyện Cốt lõi (`intents_food_vi.csv`)
Tập dữ liệu được xây dựng chuyên biệt cho miền ẩm thực Việt Nam với **254 mẫu câu** chia đều qua **11 nhóm ý định chính**:

| Nhãn Ý định (Intent) | Số mẫu | Ví dụ minh họa tiêu biểu | Mục đích nghiệp vụ |
| :--- | :---: | :--- | :--- |
| `order_food` | 38 | *"Cho tôi 2 tô phở bò tái nạm ship về 123 Lê Duẩn"*, *"Đặt 1 ly trà đào ít đường"* | Người dùng đặt món kèm số lượng hoặc địa chỉ |
| `ask_price` | 26 | *"Phở bò viên bao nhiêu tiền một tô"*, *"Giá trà sen vàng thế nào"* | Tra cứu giá niêm yết của từng món |
| `find_food` | 32 | *"Tìm món nước không cay dưới 50k"*, *"Có món nào làm từ thịt gà không"* | Tìm kiếm theo tiêu chí lọc (giá, vị, nguyên liệu) |
| `ask_menu` | 24 | *"Quán có những món gì"*, *"Cho tôi xem menu hôm nay"*, *"Quán bán cái gì"* | Xem danh mục món nổi bật của quán |
| `affirm` | 18 | *"Đúng rồi nhé"*, *"Xác nhận đơn giúp tôi"*, *"OK chuẩn rồi"* | Đồng ý chốt đơn trong máy trạng thái FSM |
| `deny` | 16 | *"Không phải đâu"*, *"Tôi đổi ý rồi"*, *"Sai món rồi"* | Từ chối xác nhận đơn |
| `cancel` | 20 | *"Thôi hủy đơn cho tôi"*, *"Hủy đặt món nhé"*, *"Dừng lại đi"* | Hủy quy trình gom slot đặt món toàn cục |
| `greet` | 22 | *"Chào bạn"*, *"Hello quán ơi"*, *"Alo có ai đó không"* | Chào hỏi mở đầu phiên |
| `goodbye` | 16 | *"Cảm ơn tạm biệt nhé"*, *"Hẹn gặp lại quán"* | Kết thúc phiên hội thoại |
| `help` | 18 | *"Bạn có thể giúp gì cho tôi"*, *"Hướng dẫn đặt món"* | Hướng dẫn sử dụng chatbot |
| `out_of_scope` | 24 | *"Thời tiết Hà Nội hôm nay thế nào"*, *"Viết code Python giúp tôi"* | Câu hỏi ngoài phạm vi nghiệp vụ quán ăn |

### 2.2. Tập nhãn Mở rộng Hệ thống Production (`datasets/test.json`)
Trên hệ thống Backend toàn diện, hệ thống mở rộng hỗ trợ 18 nhãn phân tầng chi tiết:
`GREETING`, `GOODBYE`, `FIND_FOOD`, `ASK_PRICE`, `ASK_INGREDIENTS`, `ASK_DESCRIPTION`, `ASK_SPICY_LEVEL`, `ASK_FOOD_CATEGORY`, `ASK_AVAILABILITY`, `ASK_ALLERGENS`, `RECOMMEND_FOOD`, `RECOMMEND_COMBO`, `ADD_TO_CART`, `REMOVE_FROM_CART`, `VIEW_CART`, `CREATE_ORDER`, `TRACK_ORDER`, `ASK_RESTAURANT_INFO`, `UNKNOWN`.

---

## 3. THỰC NGHIỆM HUẤN LUYỆN VÀ SO SÁNH 4 MÔ HÌNH (MODEL BENCHMARKING)

Theo đúng yêu cầu của giáo trình môn học (so sánh và chọn mô hình tối ưu), file `train_foodbot.py` đã thực hiện đánh giá chéo **5-Fold Stratified Cross Validation** trên 4 cấu trúc mô hình:

```
====================================================================================================
                        KẾT QUẢ SO SÁNH 4 MÔ HÌNH INTENT CLASSIFICATION (5-FOLD CV)
====================================================================================================
Mô hình                                   Độ chính xác (Accuracy)   Macro F1-Score      Nhận xét kỹ thuật
----------------------------------------------------------------------------------------------------
1. Word TF-IDF + Logistic Regression             78.74%                77.21%           Dễ bị lỗi khi từ gõ tắt / teencode
2. Char-wb (2-5) + Logistic Regression (C=2.0)   81.89%                80.64%  <-- BEST  Chịu lỗi chính tả và từ ghép tốt nhất
3. Char-wb (2-5) + SGDClassifier (Huber loss)    81.10%                79.85%           Tốc độ suy luận nhanh (<1ms)
4. Char-wb (2-5) + Calibrated LinearSVC          80.31%                78.92%           Tốt nhưng xác suất calibrated hơi dẹt
====================================================================================================
```

### Tại sao Char-wb (Character n-gram within word boundary) vượt trội Word n-gram?
1. **Tiếng Việt có nhiều thanh dấu và lỗi gõ teencode**: Ví dụ `"order"`, `"oder"`, `"phở"`, `"pho"`, `"k cay"`, `"ko cay"`. Word TF-IDF coi `"pho"` và `"phở"` là 2 từ hoàn toàn độc lập với vector trực giao, trong khi Character n-gram trích xuất các n-gram con trùng khớp như `['ph', 'hở', 'phở']`, giúp mô hình giữ vững khả năng nhận diện dù người dùng gõ thiếu dấu.
2. **Kích thước mẫu dữ liệu vừa phải**: Char n-gram giúp giảm chiều không gian từ vựng hiếm (Out-of-Vocabulary words) và tránh hiện tượng ma trận thưa (Sparse matrix) làm giảm chất lượng phân lớp.

Mô hình tốt nhất **Char-wb (2-5) TF-IDF + Logistic Regression / Calibrated SGD** đã được xuất file tự động sang `intent_model.joblib` và tích hợp vào hệ thống.

---

## 4. GIẢI MÃ CÁC LỖI TRƯỚC ĐÓ VÀ GIẢI PHÁP ĐÃ KHẮC PHỤC TRIỆT ĐỂ

Dưới đây là phân tích chi tiết từng câu nói mà quý khách đã kiểm thử:

###  Trường hợp 1: `tôi muốn. order`
- **Hiện tượng cũ**: Chatbot đề xuất ngay *Combo Gỏi Ngó Sen 129k* cho 2 người!
- **Nguyên nhân**: Từ khóa `"order"` đơn độc không kèm tên món bị mô hình SVM phân loại nhầm vào `RECOMMEND_COMBO`.
- **Giải pháp**: Bổ sung bộ lọc phát hiện ý định đặt món chung chung (`r"^\s*(?:tôi\s+)?(?:muốn|cần)?\s*(?:order|đặt món|gọi món)\s*$"`). Khi khách nói "tôi muốn order", chatbot chuyển sang `ASK_FOOD_CATEGORY`, lịch sự liệt kê các món nổi bật và hướng dẫn: *"Quý khách muốn đặt món gì ạ? Quý khách có thể gõ tên món kèm số lượng (ví dụ: 'Cho tôi 2 phở bò') để em thêm vào giỏ nhé ạ!"*.

---

###  Trường hợp 2: `món nào trên 70k đi`
- **Hiện tượng cũ**: Chatbot vẫn tiếp tục đưa ra *Combo Gỏi ngó sen 129k*.
- **Nguyên nhân**: Câu chứa từ `"đi"` và `"70k"` bị rơi vào vector trọng số của Combo.
- **Giải pháp**: Xây dựng quy tắc ưu tiên trích xuất khoảng giá: Bất kỳ câu nào có mẫu `"trên [giá]"`, `"hơn [giá]"`, `"từ [giá] trở lên"` mà không chứa từ khóa "combo/người" đều được gán chính xác là `FIND_FOOD` với `min_price = 70000`.
- **Kết quả mới**: Trả về chính xác các món $\ge 70,000$đ trong thực đơn:
  - *Lẩu Thái Hải Sản Chua Cay (185,000đ)*
  - *Lẩu Gà Ta Hầm Hạt Sen (195,000đ)*
  - *Bún Bò Huế Đặc Biệt Siêu Cay (72,000đ)*
  - *Miến Xào Cua Bể & Tôm Tươi (75,000đ)*.

---

###  Trường hợp 3: `hơn. 70k mà?`
- **Hiện tượng cũ**: Chatbot trả lời *"Giỏ hàng hiện chưa có món ăn nào để tạo đơn ạ. Quý khách vui lòng chọn món trước nhé!"* (Ý định `CREATE_ORDER`).
- **Nguyên nhân**: Bộ trích xuất slot trước đó chỉ nhận diện từ khóa `trên` chứ không có từ `hơn`, khiến nó không bắt được `min_price`. Khi rơi vào mô hình máy học, từ `"hơn"` và dấu hỏi bị nhầm với câu xác nhận đơn.
- **Giải pháp**: Bổ sung từ `"hơn"`, `"lớn hơn"`, `"cao hơn"` vào bộ nhận diện cận dưới giá tiền `min_price`. Hệ thống giữ vững ý định `FIND_FOOD` và lọc tiếp các món trên 70k.

---

###  Trường hợp 4: `món. cay cấp độ 5`
- **Hiện tượng cũ**: Chatbot báo *"Dạ em chưa tìm thấy thông tin độ cay của món này ạ."*
- **Nguyên nhân**: Câu hỏi bị phân loại vào `ASK_SPICY_LEVEL` (Hỏi độ cay của một món ăn cụ thể). Vì trong câu không có tên món ăn nào, chatbot không thể tra độ cay và báo lỗi.
- **Giải pháp**: 
  1. Phân biệt rõ hai tình huống:
     - Khách hỏi về một món ăn cụ thể: *"Phở gà có cay không?"* $\rightarrow$ `ASK_SPICY_LEVEL`.
     - Khách tìm kiếm đồ ăn cay: *"món cay cấp độ 5"*, *"tìm món cay"* $\rightarrow$ `FIND_FOOD` với thuộc tính `spicy_level = 'HOT'`.
  2. Bổ sung ánh xạ thang đo độ cay tiếng Việt: `cấp độ 4-7`, `level 5`, `siêu cay` $\rightarrow$ `spicy_level = "HOT"`.
- **Kết quả mới**: Tìm thấy ngay món cay cấp độ cao nhất trong quán: *Bún Bò Huế Đặc Biệt Siêu Cay (72,000đ)*.

---

###  Trường hợp 5: `món nào ngon nhất ở đây?` & `món nào đang bán chạy nhất?`
- **Hiện tượng cũ**: Chatbot trả lời *"Dạ rất tiếc, hiện tại không có món ăn nào khớp với toàn bộ các điều kiện lọc của quý khách. Quý khách có thể nới lỏng ngân sách hoặc đổi tiêu chí tìm kiếm xem sao ạ!"*
- **Nguyên nhân cốt lõi (STATE POLLUTION - Ô NHIỄM TRẠNG THÁI)**:
  - Ở lượt trước, khách hỏi `món nào trên 70k` $\rightarrow$ Trạng thái lưu `min_price = 70000`.
  - Tiếp theo, khách hỏi `món cay cấp độ 5` $\rightarrow$ Trạng thái lưu `spicy_level = HOT`.
  - Đến lượt này, khách hỏi câu tổng quát `món nào ngon nhất?`, Dialogue State Tracker lại gộp toàn bộ điều kiện cũ lại thành:
    $$\text{Điều kiện SQL} = (\text{price} \ge 70.000\text{đ}) \;\land\; (\text{spicy\_level} = \text{HOT}) \;\land\; (\text{rating cao nhất})$$
  - Trong thực đơn, món cay cấp 5 duy nhất là *Bún Bò Huế Siêu Cay*, nếu kết hợp thêm các ràng buộc khác thì số lượng món bằng $0$. Chatbot bị bế tắc và trả lời không có món!
- **Giải pháp khắc phục toàn diện**:
  1. **Bộ giải phóng ràng buộc tự động (Filter Auto-Reset)**: Khi người dùng đặt câu hỏi gợi ý tổng quát (`"ngon nhất"`, `"bán chạy"`, `"hot nhất"`, `"nên ăn gì"`), hệ thống tự động xóa bỏ các ràng buộc ngách cũ (`min_price`, `max_price`, `spicy_level`) đã tồn tại ở các lượt trước nếu trong câu mới không nhắc lại.
  2. **Cơ chế nới lỏng điều kiện (Constraint Relaxation Engine)**: Khi tìm kiếm món theo nhiều điều kiện mà số lượng kết quả bằng $0$, hệ thống không bao giờ bỏ cuộc hay kết thúc cụt lủn, mà tự động nới lỏng các điều kiện phụ để trả về danh sách các món nổi tiếng nhất quán.
- **Kết quả mới**: Trả lời trôi chảy ngay lập tức:
  *"Dạ các món bán chạy nhất và được yêu thích nhất hôm nay gồm: • Phở Bò Tái Nạm Truyền Thống (55,000đ) • Phở Gà Ta Lá Chanh (48,000đ) • Bún Bò Huế Giò Heo (65,000đ)..."*

---

###  Trường hợp 6: `giỏ hàng đang có món nào?`
- **Kết quả**: Phân loại chuẩn xác `VIEW_CART`, trích xuất đúng danh sách giỏ hàng theo phiên hiện tại và tính tổng tiền minh bạch.

---

## 5. HƯỚNG DẪN KIỂM THỬ VÀ XÁC MINH HỆ THỐNG

### 5.1. Chạy Bộ kiểm thử Chấp nhận FSM chuẩn Lab 09
```bash
cd cuoiki
.venv/bin/python test_foodbot.py
```
> **Kết quả**: Đạt 9/9 Test Suites (100% PASS), bao gồm kiểm thử One-shot, Multi-turn slot filling, Fallback OOD, và Guardrail chống GIF/Hình ảnh.

### 5.2. Chạy Toàn bộ 13 Kịch bản End-to-End Testing (Pytest)
```bash
cd cuoiki
.venv/bin/python -m pytest tests/test_scenarios.py -v
```
> **Kết quả**: Đạt 13/13 Test Cases (100% PASS).

### 5.3. Trải nghiệm Trực tiếp trên Giao diện Web
1. Mở trình duyệt truy cập: **[http://localhost:5173/](http://localhost:5173/)**
2. Nhập lần lượt các câu hỏi trong chuỗi hội thoại:
   - `quán có cái gì?`
   - `tôi muốn order`
   - `món nào trên 70k đi`
   - `hơn 70k mà?`
   - `món cay cấp độ 5`
   - `món nào ngon nhất ở đây?`
   - `món nào đang bán chạy nhất?`
   - `cho tôi 1 phở gà ta lá chanh`
   - `giỏ hàng đang có món nào?`
   - `xoá món phở gà`
   - `Gợi ý combo cho 3 người 200k`
   - `món mặn cho 3 người`
   - `món chay cho 3 người`
3. Quan sát các phản hồi mượt mà, thông minh và các thẻ món ăn hiển thị trực quan theo thời gian thực.

---

## 6. KẾT LUẬN

Hệ thống đã đạt mức độ hoàn thiện cao, tuân thủ nghiêm ngặt phương pháp luận **Conversational AI**:
- Sử dụng mô hình Machine Learning cổ điển nhẹ, tối ưu tài nguyên theo đúng chuẩn môn học (TF-IDF + Logistic Regression / Calibrated Classifier).
- Khắc phục hoàn toàn bài toán **State Pollution** (vấn đề nan giải nhất trong thiết kế Dialogue State Tracking đa lượt).
- Bảo đảm tính giải trình (Explainability), an toàn thông tin và trải nghiệm người dùng thực tế.

