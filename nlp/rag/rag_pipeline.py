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
        response_text = self._local_nlg_response(intent, entities, sql_data, retrieved_docs, user_query=user_query)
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
        retrieved_docs: List[Dict[str, Any]],
        user_query: str = ""
    ) -> str:
        q_lower = (user_query or "").lower().strip()

        # 0. Check GIF / Image requests
        if any(w in q_lower for w in ("[gif]", "gif", "gửi ảnh", "cho xem ảnh", "hình ảnh", "meme", "sticker")):
            return (
                "Dạ SmartFood AI hiện tại hoạt động dưới dạng văn bản và chưa hỗ trợ gửi hình ảnh/GIF. "
                "Quý khách có thể xem danh sách thực đơn bằng cách nói 'Xem menu' hoặc chọn món trực tiếp trên trang chủ ạ!"
            )

        # 0.05 Safety & Missing Anaphora Guardrails (check before RAG document fallback)
        if sql_data.get("unverified_kitchen_safety"):
            return (
                "Dạ hiện tại cơ sở dữ liệu thực đơn chưa có thông tin xác nhận việc phân tách dầu chiên hay dụng cụ chế biến riêng biệt tại bếp, "
                "nên em chưa thể đảm bảo không có nguy cơ lây nhiễm chéo. Để đảm bảo an toàn theo chế độ ăn chay hoặc dị ứng, "
                "quý khách vui lòng hỏi trực tiếp nhân viên quán trước khi đặt món ạ!"
            )

        if sql_data.get("missing_food_reference"):
            if intent in ("ASK_ALLERGENS", "ASK_INGREDIENTS") or any(
                w in q_lower for w in ("dị ứng", "đậu phộng", "tôm", "sữa", "nước mắm", "thành phần", "nguyên liệu")
            ):
                return (
                    "Dạ em chưa rõ quý khách đang muốn kiểm tra thành phần hay chất gây dị ứng của món ăn cụ thể nào ạ. "
                    "Anh/chị vui lòng cho em xin tên món cụ thể; đồng thời để đảm bảo an toàn tuyệt đối về dị ứng hoặc thành phần phụ, "
                    "quý khách nên xác nhận thêm với nhân viên quán trước khi dùng bữa nhé!"
                )
            return (
                "Dạ em chưa rõ quý khách đang nhắc tới món ăn nào ạ. "
                "Anh/chị vui lòng cho em xin tên món cụ thể (ví dụ: 'Phở bò tái nạm' hoặc 'Bún bò Huế') để em kiểm tra chính xác nhé!"
            )

        # 0.1 Check Out-of-Domain questions
        if intent == "UNKNOWN":
            if any(w in q_lower for w in ("đông không", "đông khách", "bàn trống", "còn bàn")):
                return (
                    "Dạ SmartFood AI không có dữ liệu tình trạng đông khách theo thời gian thực tại quán ạ. "
                    "Tuy nhiên, em có thể hỗ trợ anh/chị xem thực đơn ('Xem menu'), tư vấn món theo khẩu vị hoặc đặt món ngay ạ!"
                )
            return (
                "Dạ SmartFood AI là trợ lý chuyên về ẩm thực và thực đơn của nhà hàng. "
                "Câu hỏi này nằm ngoài phạm vi hỗ trợ của em. Quý khách có thể hỏi em về thực đơn ('Xem menu'), "
                "tìm món ('Tìm món nước không cay'), hoặc kiểm tra giá món ăn nhé ạ!"
            )

        # Check if RAG document matched general restaurant info / policy
        if retrieved_docs and intent in ("ASK_RESTAURANT_INFO", "ASK_ALLERGENS"):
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
                ings = f.get("ingredients", [])
                combined_text = " ".join(allergens + ings).lower()
                alg_str = ", ".join(allergens) if allergens else "không có ghi nhận chất gây dị ứng chính trong công thức"
                warning = f.get("cross_contamination_warning", "")

                # Check if user asked specifically about a substance or allergy ("dị ứng tôm", "có sữa không", "có dùng nước mắm không")
                queried_checks = [
                    ("tôm", ("tôm", "động vật có vỏ", "hải sản", "mắm ruốc")),
                    ("cua", ("cua", "động vật có vỏ", "hải sản")),
                    ("hải sản", ("hải sản", "tôm", "cua", "cá", "mực", "nghêu", "nước mắm", "mắm ruốc")),
                    ("đậu phộng", ("đậu phộng", "lạc")),
                    ("nước mắm", ("nước mắm",)),
                    ("sữa", ("sữa", "caramen", "phô mai", "bơ sữa", "dairy")),
                    ("trứng", ("trứng",)),
                    ("gluten", ("gluten", "lúa mì", "bột mì", "bánh mì", "mì")),
                    ("đậu nành", ("đậu nành", "đậu hũ", "tàu hũ", "nước tương", "xì dầu")),
                ]
                for label, kws in queried_checks:
                    if label in q_lower or (label == "đậu phộng" and "lạc" in q_lower):
                        matched_hits = [x for x in (ings + allergens) if any(k in x.lower() for k in kws)]
                        if matched_hits:
                            hit_str = ", ".join(dict.fromkeys(matched_hits))
                            if any(w in q_lower for w in ("dị ứng", "mẫn cảm", "ăn được không")):
                                return (
                                    f"CẢNH BÁO AN TOÀN: Món {f['name']} CÓ chứa thành phần liên quan đến '{label}' ({hit_str}). "
                                    f"Quý khách bị dị ứng {label} KHÔNG NÊN dùng món này ạ! Lưu ý thêm: {warning}"
                                )
                            return (
                                f"Dạ CÓ — trong thành phần món {f['name']} có ghi nhận '{hit_str}'. "
                                f"Lưu ý an toàn: {warning}"
                            )
                        else:
                            return (
                                f"Dạ trong công thức tiêu chuẩn của món {f['name']} hiện KHÔNG liệt kê '{label}' "
                                f"(chất gây dị ứng đã ghi nhận của món: {alg_str}). "
                                f"Tuy nhiên để đảm bảo an toàn với gia vị/phụ gia hoặc lây nhiễm chéo tại bếp, quý khách vui lòng xác nhận thêm với nhân viên nhé! ({warning})"
                            )

                return f"Dạ món {f['name']}: {alg_str}. Lưu ý an toàn: {warning}"
            if retrieved_docs:
                return retrieved_docs[0]["content"]
            return "Dạ nhà hàng chưa đủ dữ liệu xác nhận nguy cơ dị ứng cho món này, quý khách vui lòng liên hệ nhân viên để được hỗ trợ an toàn nhất ạ."

        if intent == "FIND_FOOD" or intent == "RECOMMEND_FOOD":
            if sql_data.get("contradiction"):
                return sql_data["contradiction"][1]
            if sql_data.get("clarification"):
                return sql_data["clarification"]
            if sql_data.get("not_found_food"):
                return (
                    f"Dạ rất tiếc, hiện tại nhà hàng chưa phục vụ món '{sql_data['not_found_food']}' trong thực đơn ạ. "
                    "Quý khách có thể gõ 'Xem menu' để tham khảo các món Việt đặc trưng của quán nhé!"
                )
            foods = sql_data.get("foods", [])
            is_drink = sql_data.get("is_drink_query", False)
            noun = "thức uống" if is_drink else "món"
            if foods:
                names = [f"• {f['name']} ({f['price']:,}đ)" for f in foods[:4]]
                list_str = "\n".join(names)
                search_t = sql_data.get("search_type")
                if search_t == "best_seller":
                    intro = f"Dạ các {noun} bán chạy nhất và được yêu thích nhất hôm nay gồm:"
                elif search_t == "price_desc":
                    intro = f"Dạ {noun} đắt nhất hiện tại là {foods[0]['name']} ({foods[0]['price']:,}đ). Các {noun} giá cao nhất trong thực đơn gồm:"
                elif search_t == "price_asc_superlative":
                    intro = f"Dạ {noun} có giá rẻ nhất hiện tại là {foods[0]['name']} ({foods[0]['price']:,}đ). Các {noun} giá tiết kiệm nhất trong thực đơn gồm:"
                elif search_t == "price_asc":
                    intro = f"Dạ các {noun} có giá ưu đãi và tiết kiệm nhất tại quán gồm:"
                elif sql_data.get("custom_intro"):
                    intro = sql_data["custom_intro"]
                else:
                    intro = f"Dạ, dựa trên yêu cầu của quý khách, em xin đề xuất các {noun} phù hợp nhất:"
                followup = sql_data.get("followup_question") or f"Quý khách muốn xem chi tiết hoặc thêm {noun} nào vào giỏ không ạ?"
                return f"{intro}\n{list_str}\n\n{followup}"
            return f"Dạ rất tiếc, hiện tại không có {noun} nào khớp với toàn bộ các điều kiện lọc của quý khách. Quý khách có thể nới lỏng ngân sách hoặc đổi tiêu chí tìm kiếm xem sao ạ!"

        if intent == "RECOMMEND_COMBO":
            combo = sql_data.get("combo")
            if combo:
                items_str = ", ".join([f"{i['quantity']}x {i['food']['name']}" for i in combo["items"]])
                return f"Dạ, em gợi ý cho quý khách {combo['combo_name']}:\nBao gồm: {items_str}.\nTổng cộng: {combo['total_amount']:,}đ (Tiết kiệm {combo['saving']:,}đ so với ngân sách {combo['budget']:,}đ).\n{combo['reason']}"
            return "Dạ với ngân sách và số người này, nhà hàng chưa tìm được combo hoàn toàn phù hợp. Quý khách có thể thử tăng nhẹ ngân sách hoặc nhờ em tư vấn món lẻ nhé ạ!"

        if intent == "ADD_TO_CART":
            add_status = sql_data.get("add_to_cart_status")
            if add_status == "MULTIPLE_MATCHES":
                foods = sql_data.get("foods", [])
                kw = sql_data.get("ambiguous_add_keyword", "này")
                list_str = "\n".join([f"• {f['name']} ({f['price']:,}đ)" for f in foods])
                sample_name = foods[0]["name"] if foods else ""
                return (
                    f"Quán hiện có {len(foods)} món '{kw}' đang phục vụ để quý khách lựa chọn:\n"
                    f"{list_str}\n\n"
                    f"Quý khách có thể bấm nút (+) trên thẻ món bên dưới để thêm nhanh vào giỏ, "
                    f"hoặc nhắn tên món cụ thể (ví dụ: 'Cho tôi 1 {sample_name}') nhé ạ!"
                )
            if add_status == "OUT_OF_STOCK":
                unavail = sql_data.get("unavailable_food_name", "này")
                return f"Dạ rất tiếc, món {unavail} hôm nay đang tạm hết nên chưa thể thêm vào giỏ hàng ạ. Quý khách có muốn chọn món khác không ạ?"
            added_items = sql_data.get("added_items", [])
            if add_status == "NOT_FOUND" or not added_items:
                return (
                    "Dạ em chưa rõ quý khách muốn thêm món cụ thể nào vào giỏ hàng ạ. "
                    "Quý khách vui lòng nhắn tên món kèm số lượng (ví dụ: 'Cho tôi 1 bún bò huế') "
                    "hoặc bấm nút (+) trên các món gợi ý bên dưới nhé!"
                )
            total = sql_data.get("total_amount", 0)
            items_str = ", ".join([f"{i['quantity']} {i['name']}" for i in added_items])
            return f"Dạ đã thêm thành công: {items_str} vào giỏ hàng! Hiện tại giỏ hàng của quý khách có tổng tiền là {total:,} đồng. Quý khách có muốn chọn thêm món gì nữa không hay muốn chốt đơn luôn ạ?"

        if intent == "REMOVE_FROM_CART":
            del_name = sql_data.get("removed_food_name")
            name_str = f" món {del_name}" if del_name else ""
            total = sql_data.get("total_amount", 0)
            return f"Dạ đã xóa thành công{name_str} khỏi giỏ hàng! Tổng tiền giỏ hàng hiện tại là {total:,} đồng ạ."

        if intent == "VIEW_CART":
            items = sql_data.get("cart_items", [])
            total = sql_data.get("total_amount", 0)
            if not items:
                return "Giỏ hàng của quý khách hiện đang trống. Quý khách tham khảo thực đơn để chọn món nhé ạ!"
            list_str = "\n".join([f"• {i['quantity']}x {i['name']} - {i['unit_price'] * i['quantity']:,}đ" for i in items])
            return f"Danh sách món trong giỏ hàng của quý khách:\n{list_str}\nTổng tiền: {total:,} đồng.\nQuý khách gõ 'Chốt đơn' để tiến hành đặt hàng nhé!"

        if intent == "CREATE_ORDER":
            created_order = sql_data.get("created_order")
            if created_order:
                return (
                    f"Dạ đơn hàng #{created_order['order_code']} của quý khách đã được xác nhận và tạo thành công! "
                    f"Tổng thanh toán: {created_order['total_amount']:,} đồng (Thanh toán khi nhận hàng COD). "
                    "Quý khách có thể hỏi 'Kiểm tra đơn hàng' để theo dõi trạng thái bất cứ lúc nào ạ!"
                )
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

        if intent == "ASK_FOOD_CATEGORY":
            foods = sql_data.get("foods", [])
            is_order_intent = any(w in q_lower for w in ("order", "đặt món", "gọi món", "mua món"))
            prefix = "Dạ quý khách muốn đặt món gì ạ? Thực đơn các món nổi bật gồm:\n" if is_order_intent else "Thực đơn các món nổi bật của quán gồm:\n"
            suffix = "\n\nQuý khách có thể gõ tên món kèm số lượng (ví dụ: 'Cho tôi 2 phở bò tái nạm') để em thêm vào giỏ nhé ạ!" if is_order_intent else "\n\nQuý khách muốn tìm theo khẩu vị (món nước, món khô, món chay, không cay) hay mức giá cụ thể nào ạ?"
            if foods:
                names = [f"• {f['name']} ({f['price']:,}đ)" for f in foods[:6]]
                list_str = "\n".join(names)
                return f"{prefix}{list_str}{suffix}"
            return "Thực đơn quán phục vụ đa dạng các món Phở, Bún bò Huế, Bún riêu, Cơm tấm, Cơm gà và Trà đào. Quý khách muốn tham khảo nhóm món nào ạ?"

        if intent == "ASK_DESCRIPTION":
            foods = sql_data.get("foods", [])
            if foods:
                f = foods[0]
                desc = f.get("description", "Món ăn truyền thống thơm ngon đậm đà.")
                return f"Món {f['name']}: {desc} Giá niêm yết: {f['price']:,} đồng/suất ({f.get('serving_size', '1 người')}). Quý khách có muốn đặt món này không ạ?"
            return "Dạ nhà hàng chưa tìm thấy thông tin mô tả chi tiết cho món ăn này ạ."

        return "Dạ em là trợ lý tư vấn ẩm thực của nhà hàng. Anh/chị có thể hỏi về giá, nguyên liệu, độ cay, tìm món theo ngân sách hoặc yêu cầu gợi ý combo ạ!"

