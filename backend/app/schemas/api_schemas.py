"""Pydantic request and response schemas for SmartFood AI."""
from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, EmailStr, Field


# User & Auth
class UserRegisterRequest(BaseModel):
    email: str
    password: str = Field(min_length=6)
    full_name: str
    phone: Optional[str] = None
    address: Optional[str] = None


class UserLoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: Dict[str, Any]


class UserResponse(BaseModel):
    id: int
    email: str
    full_name: str
    phone: Optional[str]
    address: Optional[str]
    role: str
    created_at: datetime


class UserPreferenceUpdate(BaseModel):
    preferred_diet: Optional[str] = None
    preferred_spicy_level: Optional[str] = None
    preferred_food_styles: Optional[List[str]] = None
    excluded_ingredients: Optional[List[str]] = None
    allergens: Optional[List[str]] = None
    default_budget: Optional[int] = None
    allow_history_personalization: bool = True


# Food & Menu
class FoodCategoryResponse(BaseModel):
    id: int
    name: str
    slug: str
    description: Optional[str]
    image_url: Optional[str]
    display_order: int


class FoodVariantOptionResponse(BaseModel):
    id: int
    option_name: str
    price_delta: int
    is_available: bool


class FoodVariantResponse(BaseModel):
    id: int
    name: str
    is_required: bool
    allow_multiple: bool
    options: List[FoodVariantOptionResponse]


class FoodDetailResponse(BaseModel):
    id: int
    name: str
    slug: str
    description: str
    price: int
    image_url: str
    category_id: int
    category_name: str
    category_slug: str = ""
    item_type: str = "FOOD"
    is_available: bool
    serving_size: str
    preparation_time: int
    food_style: Optional[str]
    diet_type: Optional[str]
    spicy_level: Optional[str]
    temperature: Optional[str]
    flavors: List[str]
    meal_times: List[str]
    ingredients: List[str]
    allergens: List[str]
    allergen_data_verified: bool
    cross_contamination_warning: Optional[str]
    rating_avg: float
    rating_count: int
    variants: List[FoodVariantResponse]


# Cart & Order
class CartItemAddRequest(BaseModel):
    food_id: int
    quantity: int = 1
    selected_options: Optional[List[Dict[str, Any]]] = None
    note: Optional[str] = None


class CartItemResponse(BaseModel):
    id: int
    food_id: int
    name: str
    image_url: str
    quantity: int
    unit_price: int
    subtotal: int
    note: Optional[str]


class CartResponse(BaseModel):
    items: List[CartItemResponse]
    total_amount: int
    total_items: int


class OrderCreateRequest(BaseModel):
    recipient_name: str
    recipient_phone: str
    delivery_address: str
    payment_method: str = "COD"
    note: Optional[str] = None
    conversation_uid: Optional[str] = None


class OrderResponse(BaseModel):
    id: int
    order_code: str
    status: str
    subtotal_amount: int
    shipping_fee: int
    total_amount: int
    recipient_name: str
    recipient_phone: str
    delivery_address: str
    created_at: datetime
    items: List[Dict[str, Any]]


# Chatbot
class ChatRequest(BaseModel):
    conversation_uid: Optional[str] = None
    message: str
    session_key: Optional[str] = None


class ChatResponse(BaseModel):
    conversation_uid: str
    sender_role: str = "ASSISTANT"
    message: str
    detected_intent: str
    detected_entities: Dict[str, Any]
    referenced_foods: List[FoodDetailResponse]
    suggested_quick_replies: List[str]
    ai_mode: str
    latency_ms: float
    cart_summary: Optional[CartResponse] = None
