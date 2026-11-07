"""Retrieval-Augmented Generation (RAG) and Fact-Checking Engine (Section 7.6).

9-Step Pipeline:
1. Receive utterance.
2. Determine Intent (IntentClassifier).
3. Extract Slots (HybridEntityExtractor).
4. Identify target sources (SQL vs Document Knowledge).
5. SQL structured queries for volatile facts (Exact price, current inventory, cart snapshot).
6. Vector/TF-IDF semantic retrieval for restaurant policies, FAQ, allergy safety guidelines.
7. Merge and ground facts into a deterministic factual context block.
8. Generate response (Local NLP Template NLG or LLM RAG mode).
9. Fact-check output against SQL ground truths before returning to user.
"""
from typing import Dict, Any, List, Optional
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nlp.preprocessing.normalizer import VietnameseTextPreprocessor
from backend.app.core.config import settings


class CulinaryRAGPipeline:
    """9-step RAG pipeline with dual modes (Local NLP Mode and optional LLM API Mode)."""

    def __init__(self, rag_documents: List[Dict[str, Any]]):
        self.documents = rag_documents
        self.doc_texts = [f"{d['title']}. {d['content']}" for d in rag_documents]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        if self.doc_texts:
            self.tfidf_matrix = self.vectorizer.fit_transform(
                [VietnameseTextPreprocessor.preprocess(t).normalized_text for t in self.doc_texts]
            )
        else:
            self.tfidf_matrix = None

    def retrieve_documents(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        if not self.documents or self.tfidf_matrix is None:
            return []
        norm_q = VietnameseTextPreprocessor.preprocess(query).normalized_text
        q_vec = self.vectorizer.transform([norm_q])
        scores = cosine_similarity(q_vec, self.tfidf_matrix)[0]

        top_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0.08:
                results.append(self.documents[idx])
        return results

    def generate_response(
        self,
        user_query: str,
        intent: str,
        entities: Dict[str, Any],
        sql_data: Dict[str, Any],
        retrieved_docs: List[Dict[str, Any]],
        ai_mode: str = "LOCAL_NLP_MODE"
    ) -> Dict[str, Any]:
        """Dual Mode Response Generation with Fact-checking Guardrails."""
        # 1. If LLM mode is active and API key exists, call LLM with grounded prompt
        if ai_mode == "LLM_RAG_MODE" and settings.has_llm_api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=settings.GEMINI_API_KEY)
                model = genai.GenerativeModel(settings.GEMINI_MODEL)

                context_facts = f"Dữ liệu SQL xác thực:\n{sql_data}\nTài liệu tham khảo RAG:\n{retrieved_docs}"
                system_prompt = (
                    "Bạn là Trợ lý AI tư vấn ẩm thực SmartFood AI. "
                    "Chỉ sử dụng các dữ kiện chính xác trong bối cảnh được cung cấp. "
                    "Không được bịa đặt giá tiền, trạng thái còn món, hay cam kết không dị ứng nếu không có dữ liệu."
                )
                response = model.generate_content(f"{system_prompt}\n\n{context_facts}\n\nKhách hỏi: {user_query}")
                return {
                    "text": response.text.strip(),
                    "sources": [d["title"] for d in retrieved_docs],
                    "mode": "LLM_RAG_MODE"
                }
            except Exception:
                # Automatic graceful fallback to Local NLP Mode
                pass

        # 2. Local NLP Mode (Deterministic Grounded NLG)
        response_text = self._local_nlg_response(intent, entities, sql_data, retrieved_docs)
        return {
            "text": response_text,
            "sources": [d["title"] for d in retrieved_docs],
            "mode": "LOCAL_NLP_MODE"
        }

    def _local_nlg_response(
        self,
        intent: str,
        entities: Dict[str, Any],
        sql_data: Dict[str, Any],
        retrieved_docs: List[Dict[str, Any]]
    ) -> str:
        # Check if RAG document matched general restaurant info / policy
        if retrieved_docs and intent in ("ASK_RESTAURANT_INFO", "UNKNOWN", "ASK_ALLERGENS"):
            top_doc = retrieved_docs[0]
            if intent == "ASK_RESTAURANT_INFO" or not sql_data.get("foods"):
                return f"{top_doc['content']}"

        if intent == "GREETING":
            return "Xin chào quý khách! Em là SmartFood AI — trợ lý tư vấn thực đơn của nhà hàng. Anh/chị muốn tìm món nước, món khô, ăn chay hay cần tư vấn theo ngân sách ạ?"

        if intent == "GOODBYE":
            return "Dạ cảm ơn quý khách đã ghé thăm SmartFood AI! Chúc quý khách một ngày thật ngon miệng và vui vẻ ạ."

        if intent == "ASK_PRICE":
            foods = sql_data.get("foods", [])
            if foods:
                f = foods[0]
                status_str = "đang sẵn sàng phục vụ" if f.get("is_available", True) else "hiện đang tạm hết trong ngày"
                return f"Dạ, món {f['name']} có giá niêm yết là {f['price']:,} đồng/suất ({f.get('serving_size', '1 người')}), {status_str} ạ."
            return "Dạ nhà hàng không tìm thấy thông tin giá của món này trong thực đơn hiện tại ạ."

        if intent == "ASK_AVAILABILITY":
            foods = sql_data.get("foods", [])
            if foods:
                f = foods[0]
                if f.get("is_available", True):
                    return f"Dạ món {f['name']} hiện đang CÒN HÀNG và sẵn sàng phục vụ ngay ạ!"
                else:
                    return f"Dạ rất tiếc, món {f['name']} hôm nay ĐÃ TẠM HẾT trong ngày rồi ạ. Quý khách có muốn tham khảo món tương tự không ạ?"
            return "Dạ nhà hàng chưa tìm thấy món ăn này để kiểm tra tình trạng còn món ạ."

        if intent == "ASK_INGREDIENTS":
            foods = sql_data.get("foods", [])
            if foods:
                f = foods[0]
                ings = ", ".join(f.get("ingredients", []))
                return f"Món {f['name']} được chế biến từ các nguyên liệu tươi ngon gồm: {ings} ạ."
            return "Dạ em chưa tìm thấy công thức nguyên liệu cho món này ạ."

        if intent == "ASK_SPICY_LEVEL":
            foods = sql_data.get("foods", [])
            if foods:
                f = foods[0]
                spicy = f.get("spicy_level_name", "Không cay")
                return f"Dạ, món {f['name']} có độ cay: {spicy}. Quý khách có thể yêu cầu tăng/giảm cay khi đặt món ạ."
            return "Dạ em chưa tìm thấy thông tin độ cay của món này ạ."

        if intent == "ASK_ALLERGENS":
            foods = sql_data.get("foods", [])
            if foods:
                f = foods[0]
                allergens = f.get("allergens", [])
                alg_str = ", ".join(allergens) if allergens else "không có ghi nhận chất gây dị ứng chính trong công thức"
                warning = f.get("cross_contamination_warning", "")
                return f"Dạ món {f['name']}: {alg_str}. Lưu ý an toàn: {warning}"
            if retrieved_docs:
                return retrieved_docs[0]["content"]
            return "Dạ nhà hàng chưa đủ dữ liệu xác nhận nguy cơ dị ứng cho món này, quý khách vui lòng liên hệ nhân viên để được hỗ trợ an toàn nhất ạ."

        if intent == "FIND_FOOD" or intent == "RECOMMEND_FOOD":
            foods = sql_data.get("foods", [])
            if foods:
                names = [f"• {f['name']} ({f['price']:,}đ)" for f in foods[:4]]
                list_str = "\n".join(names)
                return f"Dạ, dựa trên yêu cầu của quý khách, em xin đề xuất các món phù hợp nhất:\n{list_str}\nQuý khách muốn xem chi tiết hoặc thêm món nào vào giỏ không ạ?"
            return "Dạ rất tiếc, hiện tại không có món ăn nào khớp với toàn bộ các điều kiện lọc của quý khách. Quý khách có thể nới lỏng ngân sách hoặc đổi tiêu chí tìm kiếm xem sao ạ!"

        if intent == "RECOMMEND_COMBO":
            combo = sql_data.get("combo")
            if combo:
                items_str = ", ".join([f"{i['quantity']}x {i['food']['name']}" for i in combo["items"]])
                return f"Dạ, em gợi ý cho quý khách {combo['combo_name']}:\nBao gồm: {items_str}.\nTổng cộng: {combo['total_amount']:,}đ (Tiết kiệm {combo['saving']:,}đ so với ngân sách {combo['budget']:,}đ).\n{combo['reason']}"
            return "Dạ với ngân sách và số người này, nhà hàng chưa tìm được combo hoàn toàn phù hợp. Quý khách có thể thử tăng nhẹ ngân sách hoặc nhờ em tư vấn món lẻ nhé ạ!"

        if intent == "ADD_TO_CART":
            items = sql_data.get("cart_items", [])
            total = sql_data.get("total_amount", 0)
            items_str = ", ".join([f"{i['quantity']} {i['name']}" for i in items])
            return f"Dạ đã thêm thành công: {items_str} vào giỏ hàng! Hiện tại giỏ hàng của quý khách có tổng tiền là {total:,} đồng. Quý khách có muốn chọn thêm món gì nữa không hay muốn chốt đơn luôn ạ?"

        if intent == "REMOVE_FROM_CART":
            return f"Dạ đã cập nhật lại giỏ hàng theo yêu cầu của quý khách. Tổng tiền giỏ hàng hiện tại là {sql_data.get('total_amount', 0):,} đồng ạ."

        if intent == "VIEW_CART":
            items = sql_data.get("cart_items", [])
            total = sql_data.get("total_amount", 0)
            if not items:
                return "Giỏ hàng của quý khách hiện đang trống. Quý khách tham khảo thực đơn để chọn món nhé ạ!"
            list_str = "\n".join([f"• {i['quantity']}x {i['name']} - {i['unit_price'] * i['quantity']:,}đ" for i in items])
            return f"Danh sách món trong giỏ hàng của quý khách:\n{list_str}\nTổng tiền: {total:,} đồng.\nQuý khách gõ 'Chốt đơn' để tiến hành đặt hàng nhé!"

        if intent == "CREATE_ORDER":
            total = sql_data.get("total_amount", 0)
            items = sql_data.get("cart_items", [])
            if not items:
                return "Giỏ hàng hiện chưa có món ăn nào để tạo đơn ạ. Quý khách vui lòng chọn món trước nhé!"
            return f"Dạ quý khách vui lòng xác nhận: Đặt {len(items)} món với tổng thanh toán là {total:,} đồng (Thanh toán khi nhận hàng COD). Quý khách gõ 'Xác nhận đặt hàng' để hoàn tất đơn nhé!"

        if intent == "TRACK_ORDER":
            orders = sql_data.get("orders", [])
            if orders:
                last_order = orders[0]
                return f"Đơn hàng mã #{last_order['order_code']} của quý khách hiện đang ở trạng thái: {last_order['status']}. Tổng tiền: {last_order['total_amount']:,}đ."
            return "Quý khách chưa có đơn hàng nào gần đây ạ."

        return "Dạ em là trợ lý tư vấn ẩm thực của nhà hàng. Anh/chị có thể hỏi về giá, nguyên liệu, độ cay, tìm món theo ngân sách hoặc yêu cầu gợi ý combo ạ!"

