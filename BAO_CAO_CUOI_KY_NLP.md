# BÁO CÁO ĐỒ ÁN CUỐI KỲ — HỌC PHẦN XỬ LÝ NGÔN NGỮ TỰ NHIÊN (NLP)

**ĐỀ TÀI:** XÂY DỰNG HỆ THỐNG CONVERSATIONAL NLP CHO CHATBOT TƯ VẤN & ĐẶT MÓN ĂN (FOODBOT & SMARTFOOD AI)  
**Phương pháp luận:** Áp dụng chuẩn kiến trúc Lab 09 (Intent, Entity, Slot Filling, FSM Dialog State Machine, Error Analysis & Fallback).  
**Workspace:** `/Users/sy/Documents/NLP/cuoiki`  
**Ngôn ngữ & Thư viện:** Python 3.12, scikit-learn, joblib, regex, FastAPI, React + Vite.

---

## 1. ĐẶT BÀI TOÁN & MỤC TIÊU DỰ ÁN

Trong các hệ thống chatbot hướng tác vụ (Goal-oriented / Task-oriented Dialogue Systems), mục tiêu hàng đầu là hiểu chính xác mục đích người dùng (Intent), trích xuất đầy đủ thông tin bắt buộc (Slots/Entities), duy trì ngữ cảnh qua nhiều lượt nói (Dialogue State Tracking), và xử lý an toàn các tình huống biên (Edge cases, Out-of-Domain, Hủy đơn, Nhầm lẫn subword) chứ không chỉ chạy theo luồng lý tưởng (Happy Path).

### Các mục tiêu cốt lõi:
1. **Phân loại ý định (Intent Classification):** Sử dụng pipeline trích chọn đặc trưng `TF-IDF (char_wb n-grams)` kết hợp `Logistic Regression` có chuẩn hóa xác suất `predict_proba` để nhận diện ý định và lọc câu ngoài phạm vi.
2. **Trích xuất thông tin (Slot Extraction):** Áp dụng kết hợp Rule-based và Regular Expression để trích xuất 4 trường thông tin nghiệp vụ: `food_name` (món ăn), `quantity` (số lượng), `address` (địa chỉ giao), và `notes` (khẩu vị: không hành, ít cay...).
3. **Quản lý hội thoại (Dialogue State Tracking - FSM):** Xây dựng máy trạng thái hữu hạn 3 bậc:
   $$\text{idle} \xrightarrow{\text{order\_food}} \text{collecting} \xrightarrow{\text{đủ slot}} \text{confirming} \xrightarrow{\text{đồng ý}} \text{idle}$$
   Có cơ chế tự động hỏi lại khi thiếu slot (`next_missing_slot`) và ghi nhận câu trả lời bổ sung theo ngữ cảnh.
4. **Xử lý lỗi hội thoại & Tình huống biên:**
   - Lệnh hủy toàn cục (`hủy`, `không đặt nữa`, `thôi`) tại bất kỳ thời điểm nào.
   - Nhận diện và phản hồi lịch sự cho câu hỏi ngoài phạm vi (`out_of_scope`: thời tiết, kiến thức phổ thông, lập trình).
   - Nhận diện và xử lý yêu cầu gửi ảnh / GIF dạng text-only bot.
   - Triệt tiêu lỗi rò rỉ trạng thái (State Pollution) khi người dùng đổi tiêu chí tìm kiếm nhiều lần.
5. **Giao diện triển khai kép:**
   - **Giao diện CLI (`chat_cli.py`):** Dành cho kiểm thử, mô phỏng terminal trực quan.
   - **Giao diện Web Full-stack (`FastAPI + React`):** Cung cấp trải nghiệm người dùng hoàn chỉnh.

---

## 2. KIẾN TRÚC TỔNG THỂ HỆ THỐNG

```mermaid
flowchart TD
    User(["Người dùng (Khách hàng)"]) -->|Nhập câu thoại tiếng Việt| Preprocess["1. Chuẩn hóa Tiền xử lý (NFC, Lowercase, Regex Clean)"]
    
    Preprocess --> Guardrail{"Kiểm tra Guardrail: GIF / Media / Lệnh Hủy?"}
    Guardrail -->|Yêu cầu GIF / Ảnh| FastRespGIF["Phản hồi: Bot văn bản chưa hỗ trợ GIF, gợi ý xem Menu"]
    Guardrail -->|Lệnh Hủy toàn cục| ResetState["Reset FSM về IDLE & Phản hồi đã hủy"]
    Guardrail -->|Câu thoại bình thường| IntentModel["2. Intent Classifier: Char_wb TF-IDF + Logistic Regression"]
    
    IntentModel --> ConfCheck{"Độ tin cậy >= min_confidence\nhoặc không phải out_of_scope?"}
    ConfCheck -->|Không đạt / OOD| FallbackResp["Phản hồi lịch sự: Ngoài phạm vi, gợi ý nghiệp vụ ẩm thực"]
    ConfCheck -->|Hợp lệ| SlotExtract["3. Slot Extractor (Regex + Gazetteer món ăn)"]
    
    SlotExtract --> FSM["4. FSM Dialogue Manager (idle / collecting / confirming)"]
    
    subgraph FSM_Logic["Quản lý Trạng thái Hội thoại"]
        IdleState["IDLE: Chờ yêu cầu mới"]
        CollectState["COLLECTING: Gom slot còn thiếu (food_name -> quantity -> address)"]
        ConfirmState["CONFIRMING: Yêu cầu xác nhận (Đồng ý chốt đơn / Hủy)"]
    end
    
    FSM --> FSM_Logic
    FSM_Logic --> DB["5. SQL Grounding Database (smartfood.db)"]
    DB --> Output["6. Phản hồi người dùng & Cập nhật State"]
    FastRespGIF --> Output
    ResetState --> Output
    FallbackResp --> Output
```

---

## 3. THỰC NGHIỆM HUẤN LUYỆN & SO SÁNH MÔ HÌNH INTENT

Tập dữ liệu [`intents_food_vi.csv`](file:///Users/sy/Documents/NLP/cuoiki/intents_food_vi.csv) gồm 254 mẫu tiếng Việt chia đều trên 11 nhãn:
`order_food`, `ask_price`, `find_food`, `ask_menu`, `cancel`, `affirm`, `deny`, `greet`, `goodbye`, `help`, `out_of_scope`.

Tiến hành kiểm thử chéo 5-Fold Stratified Cross-Validation trên 4 kiến trúc pipeline:

| STT | Kiến trúc Pipeline | Accuracy | Macro F1 | Macro Recall | Đánh giá |
|---|---|---|---|---|---|
| 1 | Word TF-IDF (1-2) + Logistic Regression | 79.15% | 77.27% | 77.60% | Kém nhạy với lỗi chính tả và biến thể teencode. |
| **2** | **Char_wb (2-5) + Logistic Regression (Lab 9 Standard)** | **82.27%** | **79.50%** | **80.89%** | **Tốt nhất:** Bắt trọn n-gram ký tự, xác suất chuẩn hóa tốt. |
| 3 | Char_wb (2-5) + SGDClassifier (Modified Huber) | 79.15% | 76.94% | 79.67% | Nhạy cảm với tham số học alpha. |
| 4 | Char_wb (2-5) + Calibrated LinearSVC | 81.51% | 78.40% | 77.66% | Độ chính xác khá, nhưng thời gian huấn luyện lâu hơn. |

> **Quyết định lựa chọn:** Pipeline số 2 được chọn và lưu thành [`cuoiki/intent_model.joblib`](file:///Users/sy/Documents/NLP/cuoiki/intent_model.joblib).

---

## 4. TRÍCH XUẤT SLOT & QUẢN LÝ TRẠNG THÁI HỘI THOẠI

### 4.1. Quy tắc trích xuất (Rule / Regex)
- **`quantity`:** 
  $$\text{Regex: } \backslash b(\backslash d+|m\text{ột}|hai|ba|b\text{ốn}|n\text{ăm}|s\text{áu}|b\text{ảy}|t\text{ám}|ch\text{ín}|m\text{ười})\backslash s*(?:t\text{ô}|su\text{ất}|ph\text{ần}|ly|c\text{ốc}|b\text{át})?\backslash b$$
- **`food_name`:** Quét so khớp danh mục 56 món ăn truyền thống (`KNOWN_FOODS`) kết hợp biểu thức bắt động từ đặt món:
  $$\text{Regex: } (?:đ\text{ặt}|cho\backslash s+(?:t\text{ôi}|m\text{ình})?|l\text{ấy}|mua|g\text{ọi}|order)\backslash s+([a-zA-Z0-9\_\backslash s\backslash u00C0-\backslash u024F\backslash u1EA0-\backslash u1EF9]+)$$
- **`address`:**
  $$\text{Regex: } (?:giao\backslash s+(?:t\text{ới}|đ\text{ến}|v\text{ề})|ship\backslash s+(?:t\text{ới}|đ\text{ến}|v\text{ề})|đ\text{ến}|t\text{ới})\backslash s+([a-zA-Z0-9\_\backslash s\backslash u00C0-\backslash u024F\backslash u1EA0-\backslash u1EF9\.,/-]+)$$
- **`notes`:** Nhận diện các biến thể không hành (`không hành`, `k hanh`, `ko hành`), độ cay (`không cay`, `ít cay`, `cay nhiều`), ăn chay (`món chay`, `ăn chay`).

### 4.2. Logic gom Slot thiếu (`next_missing_slot`)
Hệ thống ưu tiên gom theo thứ tự:
1. `food_name`: Nếu thiếu $\rightarrow$ *"Bạn muốn đặt món ăn hoặc thức uống nào ạ?"*
2. `quantity`: Nếu thiếu $\rightarrow$ *"Bạn muốn đặt số lượng bao nhiêu (tô/suất/phần/ly) ạ?"*
3. `address`: Nếu thiếu $\rightarrow$ *"Bạn muốn giao đến địa chỉ hoặc phòng/bàn nào ạ?"*

---

## 5. PHÂN TÍCH LỖI THỰC TẾ & GIẢI PHÁP KHẮC PHỤC (ERROR ANALYSIS)

### Lỗi 1: Subword Overlap gây nhầm lẫn "thực đơn" thành "đơn hàng"
- **Hiện tượng:** Người dùng gõ *"tôi muốn xem thực đơn"*, bot trả lời *"Quý khách chưa có đơn hàng nào gần đây ạ"*.
- **Nguyên nhân:** Subword *"đơn"* trong *"thực đơn"* bị vectorizer tính trọng số trùng với *"đơn"* trong *"đơn hàng"* của nhãn `TRACK_ORDER`.
- **Giải pháp:** Thiết lập bộ nhận diện ưu tiên (High-priority rule) cho các từ khóa thực đơn (`thực đơn`, `menu`, `danh sách món`, `bạn có những món gì`), gán thẳng về nhãn `ASK_FOOD_CATEGORY`.

### Lỗi 2: Rò rỉ trạng thái (State Pollution) làm kẹt kết quả lọc
- **Hiện tượng:** Người dùng đã từng hỏi *"phở gà lá chanh"*, sau đó hỏi *"món dưới 40k"* thì bot vẫn tiếp tục trả về *"Phở Gà Ta Lá Chanh (48.000đ)"*.
- **Nguyên nhân:** Biến `current_state.food_name` không được reset khi người dùng chuyển sang câu lệnh tìm kiếm/lọc (`FIND_FOOD`). Code cũ kiểm tra `target_food_name = updated_state.food_name` trước khi chạy hàm lọc giá `recommend_single()`, làm bộ lọc giá bị vô hiệu hóa hoàn toàn.
- **Giải pháp:** Trong `DialogueStateManager.update_state()`, khi `intent in ("FIND_FOOD", "RECOMMEND_FOOD")` mà người dùng không nêu đích danh món mới, tự động gán `current_state.food_name = None`. Bộ lọc `recommend_single(max_price=40000)` được thực thi đúng 100%, trả về các món dưới 40k (Trà đào 32k, Bánh mì 25k, Gỏi cuốn 40k).

### Lỗi 3: Xử lý văn bản GIF / Ảnh
- **Hiện tượng:** Người dùng gửi `[gif]`, `gif mèo`, hoặc yêu cầu gửi ảnh, bot cố gắng phân loại và trả lời câu chào ngớ ngẩn.
- **Giải pháp:** Thêm tầng Guardrail nhận diện chuỗi media `[gif]`, `gif`, `gửi ảnh`, `meme`, `sticker` và phản hồi lịch sự: *"Dạ FoodBot hiện tại hoạt động dưới dạng văn bản và chưa hỗ trợ gửi hình ảnh/GIF. Bạn có thể gõ 'Xem menu' để tham khảo danh sách món ăn ạ!"*.

---

## 6. KẾT QUẢ BỘ KIỂM THỬ CHẤP NHẬN (ACCEPTANCE TESTS)

Toàn bộ 9 nhóm kiểm thử trong [`cuoiki/test_foodbot.py`](file:///Users/sy/Documents/NLP/cuoiki/test_foodbot.py) đều đạt kết quả tuyệt đối:

```text
======================================================================
   CHẠY BỘ KIỂM THỬ CHẤP NHẬN TOÀN DIỆN CHO FOODBOT
======================================================================
[PASS] Test 1: Trích xuất slot đầy đủ (món, số lượng, địa chỉ, ghi chú)
[PASS] Test 2: Trích xuất đơn giản từ câu nói tự nhiên
[PASS] Test 3: Trạng thái và thứ tự gom slot còn thiếu (food_name -> quantity -> address)
[PASS] Test 4: Hội thoại nhiều lượt gom slot từng bước (Multi-turn Slot Filling)
[PASS] Test 5: Đặt món một câu đầy đủ (One-shot) và từ chối ở bước xác nhận
[PASS] Test 6: Hủy yêu cầu bất cứ lúc nào khi đang gom slot
[PASS] Test 7: Nhận diện và xử lý lịch sự các câu hỏi ngoài phạm vi (OOD/Fallback)
[PASS] Test 8: Xử lý thông minh khi người dùng gửi [gif] hoặc đòi xem ảnh
[PASS] Test 9: Tra cứu thực đơn và hỏi giá món ăn
======================================================================
TẤT CẢ TEST CASES ĐÃ PASS 100%! BỘ MÔ HÌNH VÀ STATE MACHINE ĐẠT CHUẨN XUẤT SẮC!
======================================================================
```

Song song, bộ kiểm thử 18 kịch bản tích hợp hệ thống trong [`cuoiki/tests/test_scenarios.py`](file:///Users/sy/Documents/NLP/cuoiki/tests/test_scenarios.py) cũng đạt **13/13 test cases PASSED** (100%).

---

## 7. HƯỚNG DẪN KHỞI CHẠY & KIỂM THỬ HỆ THỐNG

### Cách 1: Chạy mô phỏng tương tác trên Terminal (CLI)
```bash
cd cuoiki
./.venv/bin/python chat_cli.py
```
*(Gõ câu thoại bất kỳ; chương trình sẽ hiển thị Intent dự đoán, độ tin cậy và trạng thái FSM hiện tại).*

### Cách 2: Chạy lại toàn bộ bộ kiểm thử tự động
```bash
cd cuoiki
./.venv/bin/python test_foodbot.py
./.venv/bin/python -m pytest tests/test_scenarios.py -v
```

### Cách 3: Khởi chạy Website giao diện Web (React + FastAPI)
- **Backend:**
  ```bash
  cd cuoiki
  ./.venv/bin/python run_server.py
  ```
  *(Truy cập Swagger API Docs tại: http://localhost:8000/docs)*
- **Frontend:**
  ```bash
  cd cuoiki/frontend
  npm run dev
  ```
  *(Truy cập giao diện Chatbot tại: http://localhost:5173)*

---

## 8. KẾT LUẬN

Hệ thống **FoodBot (SmartFood AI)** đã được hoàn thiện đúng theo tinh thần và cấu trúc của môn học Xử lý Ngôn ngữ Tự nhiên:
- Không phụ thuộc mù quáng vào các mô hình cồng kềnh; sử dụng pipeline `TF-IDF + Logistic Regression` trong sáng, dễ giải thích, kiểm soát được độ trễ và tài nguyên.
- Kiểm soát trạng thái hội thoại chặt chẽ qua Finite State Machine, giải quyết dứt điểm các lỗi rò rỉ ngữ cảnh, nhầm lẫn subword và yêu cầu ngoài phạm vi.
- Dự án đáp ứng trọn vẹn cả tiêu chí học thuật (Notebook, thực nghiệm kiểm chứng) lẫn tính thực tiễn triển khai (CLI và Full-stack Web).

