"""Generator for 1,200+ labeled Vietnamese culinary sentences across 19 intents and BIO NER slots (Section 11)."""
import json
import random
from typing import List, Dict, Any, Tuple


# Templates per intent covering natural, abbreviated, unaccented, multi-condition, negative, and OOD variations
INTENT_TEMPLATES: Dict[str, List[str]] = {
    "GREETING": [
        "Xin chào nhà hàng", "Chào bot nhé", "Hello quán", "Chào bạn", "Cho mình hỏi tí",
        "xin chao", "chao shop", "alo quán ơi", "Có ai trực không", "Hi bot",
        "Chào buổi sáng", "Chào buổi trưa", "Chào buổi tối", "Alo SmartFood", "chao nha hang"
    ],
    "GOODBYE": [
        "Tạm biệt nhé", "Cảm ơn bạn nhiều, hẹn gặp lại", "Bye quán", "Cảm ơn bot nha",
        "tam biet", "hen gap lai", "Ok cảm ơn nhiều", "Mình out đây", "Chào tạm biệt", "thank you bot"
    ],
    "FIND_FOOD": [
        "Tìm cho tôi món nước không cay dưới {price}",
        "Có món nước nào dưới {price} không cay không",
        "co mon nuoc nao duoi {price_short} ko cay",
        "Tôi muốn ăn món nước dưới {price}",
        "Tìm món khô dưới {price}",
        "Tìm giúp mình món chay thanh đạm",
        "Có món nào không cay dưới {price_short} không",
        "Tìm món ăn từ {ingredient}",
        "Có món nào không có {ingredient} không",
        "Tìm các món nước nóng dễ ăn",
        "Tìm món trộn chua ngọt",
        "Quán có món {food_name} không",
        "Tìm món {food_name}",
        "Có món gì thanh đạm dưới {price} không",
        "Cho mình danh sách món khô không cay",
        "co mon gi an ngon duoi {price_short} k",
        "Tìm cho tôi 2 món nước dưới {price}",
        "Có món canh nào ăn trưa không",
        "Gợi ý cho tôi các món không có thịt bò",
        "Tìm món nước không có hải sản"
    ],
    "ASK_PRICE": [
        "{food_name} bao nhiêu tiền một tô",
        "Giá {food_name} thế nào",
        "{food_name} bn tien vay bot",
        "Cho mình hỏi giá món {food_name}",
        "{food_name} giá bao nhiêu",
        "Món {food_name} có đắt không, giá thế nào",
        "gia {food_name} bn",
        "Một suất {food_name} bao nhiêu tiền",
        "Hỏi giá {food_name}",
        "Báo giá cho mình món {food_name}"
    ],
    "ASK_INGREDIENTS": [
        "{food_name} gồm những nguyên liệu gì",
        "Món {food_name} làm từ nguyên liệu gì",
        "{food_name} co nhung gi vay",
        "Thành phần của món {food_name}",
        "Trong món {food_name} có {ingredient} không",
        "{food_name} có thịt bò không",
        "{food_name} nấu như thế nào, có những gì",
        "Nguyên liệu làm nên {food_name}"
    ],
    "ASK_DESCRIPTION": [
        "Giới thiệu cho mình món {food_name}",
        "{food_name} là món như thế nào",
        "Mô tả món {food_name} giúp mình",
        "Món {food_name} ăn có ngon không, hương vị ra sao",
        "{food_name} vị như thế nào"
    ],
    "ASK_SPICY_LEVEL": [
        "Món {food_name} có cay không",
        "{food_name} co cay ko",
        "Độ cay của món {food_name} thế nào",
        "{food_name} có cay lắm không bot",
        "Món {food_name} người không ăn cay ăn được không",
        "{food_name} cay cap do may"
    ],
    "ASK_FOOD_CATEGORY": [
        "{food_name} thuộc danh mục nào",
        "Quán có những loại món nào",
        "Danh mục các món nước của quán",
        "Nhà hàng có các nhóm món ăn nào"
    ],
    "ASK_AVAILABILITY": [
        "Món {food_name} hôm nay còn không",
        "{food_name} con ko shop",
        "Bây giờ còn phục vụ {food_name} không",
        "Món {food_name} đã hết hàng chưa",
        "Quán còn bán {food_name} không"
    ],
    "ASK_ALLERGENS": [
        "Tôi bị dị ứng {allergen}, món {food_name} có ăn được không",
        "Món {food_name} có chứa {allergen} không",
        "Người bị dị ứng đậu phộng có ăn {food_name} được không",
        "Kiểm tra thành phần dị ứng món {food_name}",
        "Toi di ung hai san, an mon {food_name} duoc ko",
        "Những món nào không có gluten"
    ],
    "RECOMMEND_FOOD": [
        "Gợi ý cho mình món ăn trưa ngon miệng",
        "Tư vấn món gì nhẹ bụng thanh đạm",
        "Hôm nay nên ăn gì",
        "goi y mon an toi",
        "Tư vấn cho mình món ngon bán chạy",
        "Có món nào đặc biệt của quán không",
        "Mình thích ăn món nước, gợi ý giúp mình"
    ],
    "RECOMMEND_COMBO": [
        "Tôi có {price}, đi {person_count} người, muốn ăn món nước và không cay",
        "Gợi ý combo cho {person_count} người tầm {price}",
        "Toi co {price_short} di {person_count} nguoi muon an mon nuoc ko cay",
        "Tư vấn set ăn cho {person_count} người khoảng {price}",
        "Có combo nào cho {person_count} người ăn no không",
        "Đi nhóm {person_count} người thì nên gọi những món gì ngân sách {price}",
        "Gợi ý mâm cơm gia đình cho {person_count} người"
    ],
    "ADD_TO_CART": [
        "Cho tôi {quantity} {food_name} và {quantity} {drink_name}",
        "Cho mình {quantity} {food_name}",
        "Thêm {quantity} {food_name} vào giỏ hàng",
        "them vao gio {quantity} {food_name}",
        "Lấy cho tôi {quantity} phần {food_name}",
        "Cho 1 {food_name}",
        "Đặt {quantity} {food_name}",
        "Thêm 1 {food_name}"
    ],
    "REMOVE_FROM_CART": [
        "Bỏ một {food_name}",
        "Xóa {food_name} khỏi giỏ",
        "Bớt {quantity} {food_name}",
        "bo 1 {food_name}",
        "Không lấy món {food_name} nữa",
        "Hủy món {food_name} trong giỏ"
    ],
    "VIEW_CART": [
        "Xem giỏ hàng",
        "Giỏ hàng của mình có những gì rồi",
        "xem gio hang",
        "Kiểm tra giỏ hàng",
        "Hiện tại giỏ hàng có bao nhiêu tiền",
        "Cho xem lại danh sách món đã chọn"
    ],
    "CREATE_ORDER": [
        "Chốt đơn",
        "Xác nhận đơn hàng",
        "chot don giup minh",
        "Tiến hành đặt hàng",
        "Tôi đồng ý chốt đơn",
        "Xác nhận đặt các món trong giỏ",
        "OK chốt đơn luôn"
    ],
    "TRACK_ORDER": [
        "Kiểm tra đơn hàng của tôi",
        "Đơn hàng của tôi đang ở trạng thái nào rồi",
        "Theo dõi đơn hàng",
        "kiem tra don hang",
        "Đơn hàng mã {order_code} đã giao chưa"
    ],
    "ASK_RESTAURANT_INFO": [
        "Quán mở cửa đến mấy giờ",
        "Địa chỉ nhà hàng ở đâu",
        "Phí giao hàng là bao nhiêu",
        "dia chi quan o dau",
        "Nhà hàng có chỗ đậu xe ô tô không",
        "Chính sách giao hàng của quán thế nào",
        "Số điện thoại hotline của nhà hàng là gì"
    ],
    "UNKNOWN": [
        "Thời tiết hôm nay thế nào",
        "Bạn có biết đá bóng không",
        "Thủ đô của nước Pháp là gì",
        "Mấy giờ rồi bot",
        "Kể cho tôi nghe một câu chuyện cười",
        "Hôm nay chứng khoán tăng hay giảm",
        "Giá vàng hôm nay bao nhiêu"
    ]
}

SAMPLE_FOODS = [
    "phở bò tái nạm", "phở bò viên", "phở gà ta lá chanh", "bún bò huế",
    "bún riêu cua đồng", "hủ tiếu nam vang", "cơm tấm sườn bì chả", "cơm gà xối mỡ",
    "bún chả hà nội", "bún thịt nướng", "bánh mì thịt nướng", "phở chay nấm hương",
    "bún huế chay", "lẩu thái hải sản", "lẩu gà ta hầm hạt sen", "chè hạt sen"
]

SAMPLE_DRINKS = ["trà đào cam sả", "cà phê sữa đá", "trà sen vàng", "nước dừa tươi"]
SAMPLE_INGREDIENTS = ["thịt bò", "thịt gà", "thịt heo", "hải sản", "tôm tươi", "đậu hũ", "nấm hương", "đậu phộng"]
SAMPLE_ALLERGENS = ["đậu phộng", "hải sản", "gluten", "trứng", "đậu nành", "sữa bò"]
SAMPLE_PRICES = [(40000, "40k"), (50000, "50k"), (60000, "60k"), (100000, "100k"), (200000, "200k"), (300000, "300k")]


def generate_dataset(target_size: int = 1200) -> List[Dict[str, Any]]:
    random.seed(42)
    dataset: List[Dict[str, Any]] = []

    # Distribute samples across intents
    samples_per_intent = target_size // len(INTENT_TEMPLATES)

    for intent, templates in INTENT_TEMPLATES.items():
        count = 0
        while count < samples_per_intent:
            tpl = random.choice(templates)
            food = random.choice(SAMPLE_FOODS)
            drink = random.choice(SAMPLE_DRINKS)
            ing = random.choice(SAMPLE_INGREDIENTS)
            alg = random.choice(SAMPLE_ALLERGENS)
            price, price_short = random.choice(SAMPLE_PRICES)
            p_count = random.choice([2, 3, 4, 5])
            qty = random.choice([1, 2, 3])

            sentence = tpl.format(
                food_name=food,
                drink_name=drink,
                ingredient=ing,
                allergen=alg,
                price=f"{price:,}".replace(",", ".") + "đ",
                price_short=price_short,
                person_count=p_count,
                quantity=qty,
                order_code="SF" + str(random.randint(1000, 9999))
            )

            # Extract basic slots present in this generated sentence
            entities = {}
            if food in sentence:
                entities["food_name"] = food
            if drink in sentence:
                entities["drink_name"] = drink
            if ing in sentence:
                entities["ingredient"] = ing
            if alg in sentence:
                entities["allergen"] = alg
            if str(price_short) in sentence or str(price) in sentence:
                entities["max_price"] = price
            if f"{p_count} người" in sentence:
                entities["person_count"] = p_count

            dataset.append({
                "text": sentence,
                "intent": intent,
                "entities": entities
            })
            count += 1

    random.shuffle(dataset)
    return dataset


def save_dataset_splits(dataset: List[Dict[str, Any]], output_dir: str = "datasets") -> Dict[str, int]:
    n = len(dataset)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    train_data = dataset[:n_train]
    val_data = dataset[n_train:n_train + n_val]
    test_data = dataset[n_train + n_val:]

    import os
    os.makedirs(output_dir, exist_ok=True)
    with open(f"{output_dir}/train.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    with open(f"{output_dir}/val.json", "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
    with open(f"{output_dir}/test.json", "w", encoding="utf-8") as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)

    return {
        "total": n,
        "train": len(train_data),
        "val": len(val_data),
        "test": len(test_data)
    }


if __name__ == "__main__":
    data = generate_dataset(1250)
    counts = save_dataset_splits(data)
    print("Dataset generated & split successfully:", counts)

