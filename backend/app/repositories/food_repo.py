"""Food query, filtering, and serialization repository."""
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session, joinedload
from backend.app.models.entities import (
    Food, FoodCategory, FoodAttributeMapping, FoodIngredient, FoodVariant, Review
)


class FoodRepository:
    """Provides high performance structured retrieval and serialization of dishes."""

    @staticmethod
    def serialize_food(food: Food) -> Dict[str, Any]:
        style = None
        diet = None
        spicy = None
        temp = None
        flavors = []
        meals = []

        for m in food.attribute_mappings:
            group = m.attribute.attribute_group
            code = m.attribute.value_code
            if group == "FOOD_STYLE":
                style = code
            elif group == "DIET":
                diet = code
            elif group == "SPICY_LEVEL":
                spicy = code
            elif group == "TEMPERATURE":
                temp = code
            elif group == "FLAVOR":
                flavors.append(m.attribute.display_name)
            elif group == "MEAL_TIME":
                meals.append(m.attribute.display_name)

        ings = []
        allergens = set()
        for fi in food.food_ingredients:
            ings.append(fi.ingredient.name)
            for la in fi.ingredient.allergen_links:
                allergens.add(la.allergen.name)

        variants = []
        for v in food.variants:
            variants.append({
                "id": v.id,
                "name": v.name,
                "is_required": v.is_required,
                "allow_multiple": v.allow_multiple,
                "options": [
                    {
                        "id": opt.id,
                        "option_name": opt.option_name,
                        "price_delta": opt.price_delta,
                        "is_available": opt.is_available,
                    }
                    for opt in v.options
                ]
            })

        cat_slug = food.category.slug if food.category else ""
        item_type = "DRINK" if (cat_slug == "thuc-uong-tra" or style == "DRINK") else "FOOD"

        return {
            "id": food.id,
            "name": food.name,
            "slug": food.slug,
            "description": food.description,
            "price": food.price,
            "image_url": food.image_url,
            "category_id": food.category_id,
            "category_name": food.category.name if food.category else "",
            "category_slug": cat_slug,
            "item_type": item_type,
            "is_available": food.is_available,
            "serving_size": food.serving_size,
            "person_count_suitability": food.person_count_suitability,
            "preparation_time": food.preparation_time,
            "is_featured": food.is_featured,
            "food_style": style,
            "diet_type": diet,
            "spicy_level": spicy,
            "spicy_level_name": {"NONE": "Không cay", "MILD": "Cay nhẹ", "MEDIUM": "Cay vừa", "HOT": "Cay nồng"}.get(spicy, "Không cay"),
            "temperature": temp,
            "flavors": flavors,
            "meal_times": meals,
            "ingredients": ings,
            "allergens": list(allergens),
            "allergen_data_verified": food.allergen_data_verified,
            "cross_contamination_warning": food.cross_contamination_warning,
            "rating_avg": food.rating_avg,
            "rating_count": food.rating_count,
            "search_count": food.search_count,
            "variants": variants,
        }

    @classmethod
    def get_all_foods(cls, db: Session) -> List[Dict[str, Any]]:
        foods = db.query(Food).options(
            joinedload(Food.category),
            joinedload(Food.attribute_mappings).joinedload(FoodAttributeMapping.attribute),
            joinedload(Food.food_ingredients).joinedload(FoodIngredient.ingredient),
            joinedload(Food.variants).joinedload(FoodVariant.options)
        ).all()
        return [cls.serialize_food(f) for f in foods]

    @classmethod
    def find_by_name_or_alias(cls, db: Session, query: str) -> Optional[Dict[str, Any]]:
        q = query.strip().lower()
        food = db.query(Food).filter(Food.name.ilike(f"%{q}%")).first()
        if food:
            return cls.serialize_food(food)
        return None

