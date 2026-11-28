"""API Routers for Menu, Foods, and Reviews."""
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from backend.app.db.session import get_db
from backend.app.models.entities import Food, FoodCategory, Review, User
from backend.app.repositories.food_repo import FoodRepository
from backend.app.schemas.api_schemas import FoodCategoryResponse, FoodDetailResponse
from backend.app.core.security import get_current_user

router = APIRouter(prefix="/foods", tags=["Foods & Menu"])


@router.get("/categories", response_model=List[FoodCategoryResponse])
def get_categories(db: Session = Depends(get_db)):
    cats = db.query(FoodCategory).filter(FoodCategory.is_active.is_(True)).order_by(FoodCategory.display_order).all()
    return cats


@router.get("", response_model=List[FoodDetailResponse])
def get_foods(
    category_slug: Optional[str] = None,
    item_type: Optional[str] = None,
    food_style: Optional[str] = None,
    diet: Optional[str] = None,
    spicy_level: Optional[str] = None,
    max_price: Optional[int] = None,
    min_price: Optional[int] = None,
    keyword: Optional[str] = None,
    sort_by: str = Query("popular", pattern="^(popular|price_asc|price_desc|rating)$"),
    db: Session = Depends(get_db)
):
    all_serialized = FoodRepository.get_all_foods(db)
    filtered = all_serialized

    if category_slug:
        filtered = [f for f in filtered if f.get("category_slug") == category_slug]
    if item_type:
        filtered = [f for f in filtered if f.get("item_type") == item_type.upper()]
    if food_style:
        filtered = [f for f in filtered if f.get("food_style") == food_style]
    if diet:
        filtered = [f for f in filtered if f.get("diet_type") == diet]
    if spicy_level:
        filtered = [f for f in filtered if f.get("spicy_level") == spicy_level]
    if max_price:
        filtered = [f for f in filtered if f["price"] <= max_price]
    if min_price:
        filtered = [f for f in filtered if f["price"] >= min_price]
    if keyword:
        kw = keyword.lower()
        filtered = [f for f in filtered if kw in f["name"].lower() or kw in f["description"].lower()]

    if sort_by == "price_asc":
        filtered.sort(key=lambda x: x["price"])
    elif sort_by == "price_desc":
        filtered.sort(key=lambda x: x["price"], reverse=True)
    elif sort_by == "rating":
        filtered.sort(key=lambda x: x.get("rating_avg", 0), reverse=True)
    else:
        filtered.sort(key=lambda x: (x.get("is_featured", False), x.get("search_count", 0)), reverse=True)

    return filtered


@router.get("/{food_id}", response_model=FoodDetailResponse)
def get_food_detail(food_id: int, db: Session = Depends(get_db)):
    food = db.query(Food).filter(Food.id == food_id).first()
    if not food:
        raise HTTPException(status_code=404, detail="Món ăn không tồn tại.")
    food.search_count += 1
    db.commit()
    return FoodRepository.serialize_food(food)


@router.post("/{food_id}/reviews")
def add_review(food_id: int, rating: int = Query(ge=1, le=5), comment: str = Query(min_length=3), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    food = db.query(Food).filter(Food.id == food_id).first()
    if not food:
        raise HTTPException(status_code=404, detail="Món ăn không tồn tại.")
    rev = Review(user_id=user.id, food_id=food.id, rating=rating, comment=comment, is_approved=True)
    db.add(rev)
    # Recalculate average
    all_revs = db.query(Review).filter(Review.food_id == food.id).all() + [rev]
    food.rating_avg = round(sum(r.rating for r in all_revs) / len(all_revs), 1)
    food.rating_count = len(all_revs)
    db.commit()
    return {"message": "Đánh giá món ăn thành công."}
