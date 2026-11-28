"""Export and enrich training data into Rasa Open Source 3.1 NLU YAML format."""
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]


EXTRA_EXAMPLES: Dict[str, List[str]] = {
    "FIND_FOOD": [
        "Quán có bán pizza không?",
        "Quán có bán sushi không?",
        "Có món bò Kobe không?",
        "Quán có bán món ăn Hàn Quốc không?",
        "Có món nào giá 15.000đ không?",
        "Có món nào không cay không?",
        "Có món nào rẻ không?",
        "Món nào vừa rẻ vừa nhiều topping?",
        "Có món chay, không cay, dưới 30k không?",
        "Có món nước chay nhưng phải có nấm không?",
        "Có món khô, không cay, có thịt bò không?",
        "Có món nào không chứa hải sản và đậu phộng không?",
        "Có món chay nào chứa thịt bò không?",
        "Có món không cay nhưng phải thật cay không?",
        "Có món dưới 20k nhưng giá 50k không?",
        "Tôi ăn chay, có món gà nào phù hợp không?",
        "Món nào đắt nhất?",
        "Món đắt nhất của quán là gì?",
        "Món nào giá cao nhất?",
        "Món nào rẻ nhất?",
        "Món rẻ nhất của quán",
        "Món nào giá thấp nhất?",
        "Món chay nào rẻ nhất?",
        "Tìm món trên 100k",
        "Tìm món dưới 100k",
        "100k trở lên",
        "100k trở xuống",
        "món trên 100k",
        "món dưới 100k",
        "tôi muốn ăn phở",
        "tôi muốn tìm nước uống",
        "cho tôi xem nước uống",
        "Thôi bỏ giới hạn giá đi",
        "Bỏ giới hạn giá",
        "Không giới hạn tiền nữa",
        "Bỏ điều kiện cay",
        "Bỏ ăn chay đi",
        "Xóa hết điều kiện lọc",
    ],
    "RECOMMEND_FOOD": [
        "Có món nào ngon không?",
        "Quán có món gì ngon nhất?",
        "Gợi ý món bán chạy nhất hôm nay",
    ],
    "ASK_PRICE": [
        "Món đó bao nhiêu tiền?",
        "Món này giá bao nhiêu?",
        "Giá món pizza sầu riêng cá mập bao nhiêu",
    ],
    "ASK_AVAILABILITY": [
        "Còn món đó không?",
        "Món này còn không quán?",
        "Bún thang phố cổ còn không quán",
    ],
    "ASK_ALLERGENS": [
        "Món này có đậu phộng không?",
        "Món này có dùng nước mắm không?",
        "Tôi dị ứng tôm, ăn món này được không?",
        "Món chay có dùng chung dầu chiên với thịt không?",
        "Món này có sữa không?",
        "Món ăn chế biến có bị lây nhiễm chéo không?",
    ],
    "ADD_TO_CART": [
        "tôi muốn thêm bún vào giỏ hàng",
        "Cho tôi 2 phở bò tái nạm và 1 trà đào cam sả",
        "thêm món này vào giỏ",
    ],
    "UNKNOWN": [
        "Thời tiết hôm nay thế nào?",
        "Giá vàng hôm nay bao nhiêu?",
        "Hướng dẫn tôi lập trình Python",
        "Bạn có biết quán bên cạnh không?",
        "Hôm nay quán có đông không?",
        "Thủ đô của nước Pháp là gì",
        "Hôm nay trời có mưa không",
        "Code JavaScript thế nào",
        "Chứng khoán hôm nay tăng hay giảm",
    ],
}


def annotate_food_entity(text: str, food_names_lower: List[str]) -> str:
    """Wrap exact food_name mention in Rasa NLU entity markdown if present cleanly."""
    t_lower = text.lower()
    for fname in food_names_lower:
        idx = t_lower.find(fname)
        if idx != -1:
            end = idx + len(fname)
            # Avoid double-annotating or breaking inside word
            before_ok = idx == 0 or not t_lower[idx - 1].isalnum()
            after_ok = end == len(t_lower) or not t_lower[end].isalnum()
            if before_ok and after_ok:
                span = text[idx:end]
                return f"{text[:idx]}[{span}](food_name){text[end:]}"
    return text


def main():
    with open(ROOT / "datasets" / "train.json", "r", encoding="utf-8") as f:
        train_data = json.load(f)
    with open(ROOT / "datasets" / "val.json", "r", encoding="utf-8") as f:
        val_data = json.load(f)

    conn = sqlite3.connect(ROOT / "smartfood.db")
    food_rows = conn.execute("SELECT name FROM foods ORDER BY length(name) DESC").fetchall()
    conn.close()
    food_names = [r[0] for r in food_rows]
    food_names_lower = [n.lower() for n in food_names]

    grouped: Dict[str, List[str]] = defaultdict(list)
    seen = set()

    for row in train_data + val_data:
        intent = row["intent"]
        txt = row["text"].strip()
        key = (intent, txt.lower())
        if txt and key not in seen:
            seen.add(key)
            grouped[intent].append(annotate_food_entity(txt, food_names_lower))

    for intent, extras in EXTRA_EXAMPLES.items():
        for txt in extras:
            key = (intent, txt.lower())
            if key not in seen:
                seen.add(key)
                grouped[intent].append(annotate_food_entity(txt, food_names_lower))

    lines = ['version: "3.1"', "", "nlu:"]
    for intent in sorted(grouped.keys()):
        lines.append(f"- intent: {intent}")
        lines.append("  examples: |")
        for ex in grouped[intent]:
            safe_ex = ex.replace('"', "'")
            lines.append(f"    - {safe_ex}")
        lines.append("")

    # Lookup table for Vietnamese dish names
    lines.append("- lookup: food_name")
    lines.append("  examples: |")
    for fname in food_names:
        lines.append(f"    - {fname}")
    lines.append("")

    # Regex hints for Vietnamese price expressions
    lines.append("- regex: max_price")
    lines.append("  examples: |")
    lines.append(r"    - \b\d+(?:[.,]\d+)?\s*(?:k|nghìn|ngàn|đ|đồng)\b")
    lines.append("")

    out_file = ROOT / "rasa_bot" / "data" / "nlu.yml"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines), encoding="utf-8")
    total_ex = sum(len(v) for v in grouped.values())
    print(f"Generated {out_file} with {len(grouped)} intents and {total_ex} NLU examples.")


if __name__ == "__main__":
    main()
