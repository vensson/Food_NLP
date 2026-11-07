"""API Routers for Authentication and User Preferences."""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from backend.app.db.session import get_db
from backend.app.models.entities import User, Role, UserPreference
from backend.app.core.security import hash_password, verify_password, create_access_token, get_current_user
from backend.app.schemas.api_schemas import (
    UserRegisterRequest, UserLoginRequest, TokenResponse, UserResponse, UserPreferenceUpdate
)
import json

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=TokenResponse)
def register(req: UserRegisterRequest, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == req.email).first()
    if existing:
        raise HTTPException(status_code=400, detail="Email này đã được sử dụng.")

    customer_role = db.query(Role).filter(Role.name == "CUSTOMER").first()
    if not customer_role:
        customer_role = Role(name="CUSTOMER", description="Khách hàng")
        db.add(customer_role)
        db.flush()

    user = User(
        email=req.email,
        full_name=req.full_name,
        phone=req.phone,
        address=req.address,
        password_hash=hash_password(req.password),
        role_id=customer_role.id,
        is_active=True
    )
    db.add(user)
    db.flush()

    # Create default preference
    pref = UserPreference(user_id=user.id)
    db.add(pref)
    db.commit()
    db.refresh(user)

    token = create_access_token(subject=user.email, role=customer_role.name, user_id=user.id)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "email": user.email,
            "full_name": user.full_name,
            "role": customer_role.name
        }
    }


@router.post("/login", response_model=TokenResponse)
def login(req: UserLoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=400, detail="Email hoặc mật khẩu không chính xác.")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Tài khoản đã bị tạm khóa.")

    role_name = user.role.name if user.role else "CUSTOMER"
    token = create_access_token(subject=user.email, role=role_name, user_id=user.id)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "email": user.email,
            "full_name": user.full_name,
            "role": role_name
        }
    }


@router.get("/me", response_model=UserResponse)
def get_me(user: User = Depends(get_current_user)):
    return {
        "id": user.id,
        "email": user.email,
        "full_name": user.full_name,
        "phone": user.phone,
        "address": user.address,
        "role": user.role.name if user.role else "CUSTOMER",
        "created_at": user.created_at
    }


@router.put("/preferences")
def update_preferences(req: UserPreferenceUpdate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    pref = db.query(UserPreference).filter(UserPreference.user_id == user.id).first()
    if not pref:
        pref = UserPreference(user_id=user.id)
        db.add(pref)

    if req.preferred_diet is not None:
        pref.preferred_diet = req.preferred_diet
    if req.preferred_spicy_level is not None:
        pref.preferred_spicy_level = req.preferred_spicy_level
    if req.preferred_food_styles is not None:
        pref.preferred_food_styles_json = json.dumps(req.preferred_food_styles)
    if req.excluded_ingredients is not None:
        pref.excluded_ingredients_json = json.dumps(req.excluded_ingredients)
    if req.allergens is not None:
        pref.allergens_json = json.dumps(req.allergens)
    if req.default_budget is not None:
        pref.default_budget = req.default_budget
    pref.allow_history_personalization = req.allow_history_personalization

    db.commit()
    return {"message": "Cập nhật sở thích ăn uống thành công."}

