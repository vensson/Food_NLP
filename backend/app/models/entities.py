"""SQLAlchemy ORM Database Models for SmartFood AI (21 normalized tables)."""
from datetime import datetime, timezone
from typing import List, Optional
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from backend.app.db.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# Danh sách nhóm thuộc tính đơn trị (không được gán 2 giá trị cố định mâu thuẫn trên cùng 1 món)
SINGLE_VALUED_ATTRIBUTE_GROUPS = {"FOOD_STYLE", "DIET", "SPICY_LEVEL", "TEMPERATURE"}
MULTI_VALUED_ATTRIBUTE_GROUPS = {"FLAVOR", "MEAL_TIME"}
VALID_ATTRIBUTE_GROUPS = SINGLE_VALUED_ATTRIBUTE_GROUPS | MULTI_VALUED_ATTRIBUTE_GROUPS

# Phân loại nguồn gốc thuộc tính rõ ràng theo yêu cầu Mục 6
VALID_ATTRIBUTE_SOURCES = {
    "FIXED",                # Thuộc tính cố định
    "CUSTOMIZABLE",         # Thuộc tính tùy chỉnh
    "DERIVED_FROM_RECIPE",  # Thuộc tính suy ra từ công thức
    "UNKNOWN",              # Thuộc tính chưa xác định
}


class Role(Base):
    __tablename__ = "roles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(50), unique=True, nullable=False, index=True)
    description: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    users: Mapped[List["User"]] = relationship("User", back_populates="role")


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    phone: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    address: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role_id: Mapped[int] = mapped_column(ForeignKey("roles.id"), nullable=False, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow, nullable=False
    )

    role: Mapped["Role"] = relationship("Role", back_populates="users")
    preference: Mapped[Optional["UserPreference"]] = relationship(
        "UserPreference", back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    carts: Mapped[List["Cart"]] = relationship("Cart", back_populates="user", cascade="all, delete-orphan")
    orders: Mapped[List["Order"]] = relationship("Order", back_populates="user")
    reviews: Mapped[List["Review"]] = relationship("Review", back_populates="user")
    conversations: Mapped[List["Conversation"]] = relationship(
        "Conversation", back_populates="user", cascade="all, delete-orphan"
    )


class UserPreference(Base):
    __tablename__ = "user_preferences"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False, index=True
    )
    preferred_diet: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    preferred_spicy_level: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    preferred_food_styles_json: Mapped[Optional[str]] = mapped_column(Text, default="[]")
    excluded_ingredients_json: Mapped[Optional[str]] = mapped_column(Text, default="[]")
    allergens_json: Mapped[Optional[str]] = mapped_column(Text, default="[]")
    default_budget: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    allow_history_personalization: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow, nullable=False
    )

    user: Mapped["User"] = relationship("User", back_populates="preference")


class FoodCategory(Base):
    __tablename__ = "food_categories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    slug: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    image_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    display_order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    foods: Mapped[List["Food"]] = relationship("Food", back_populates="category")


class Food(Base):
    __tablename__ = "foods"
    __table_args__ = (
        Index("ix_foods_category_available", "category_id", "is_available"),
        Index("ix_foods_price", "price"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(150), unique=True, nullable=False, index=True)
    slug: Mapped[str] = mapped_column(String(160), unique=True, nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    price: Mapped[int] = mapped_column(Integer, nullable=False)
    image_url: Mapped[str] = mapped_column(String(500), nullable=False)
    category_id: Mapped[int] = mapped_column(
        ForeignKey("food_categories.id"), nullable=False, index=True
    )
    is_available: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    serving_size: Mapped[str] = mapped_column(String(80), default="1 người", nullable=False)
    person_count_suitability: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    preparation_time: Mapped[int] = mapped_column(Integer, default=15, nullable=False)  # minutes
    is_featured: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    allergen_data_verified: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    cross_contamination_warning: Mapped[Optional[str]] = mapped_column(
        String(500),
        default="Chế biến trong khu bếp chung có sử dụng đậu phộng, hải sản, trứng, sữa và gluten; không thể loại trừ hoàn toàn nguy cơ nhiễm chéo.",
        nullable=True,
    )
    rating_avg: Mapped[float] = mapped_column(Float, default=4.5, nullable=False)
    rating_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    search_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow, nullable=False
    )

    category: Mapped["FoodCategory"] = relationship("FoodCategory", back_populates="foods")
    attribute_mappings: Mapped[List["FoodAttributeMapping"]] = relationship(
        "FoodAttributeMapping", back_populates="food", cascade="all, delete-orphan"
    )
    food_ingredients: Mapped[List["FoodIngredient"]] = relationship(
        "FoodIngredient", back_populates="food", cascade="all, delete-orphan"
    )
    variants: Mapped[List["FoodVariant"]] = relationship(
        "FoodVariant", back_populates="food", cascade="all, delete-orphan"
    )
    reviews: Mapped[List["Review"]] = relationship(
        "Review", back_populates="food", cascade="all, delete-orphan"
    )


class FoodAttribute(Base):
    __tablename__ = "food_attributes"
    __table_args__ = (
        UniqueConstraint("attribute_group", "value_code", name="uq_attribute_group_code"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    attribute_group: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    value_code: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    display_name: Mapped[str] = mapped_column(String(100), nullable=False)
    is_single_valued: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    mappings: Mapped[List["FoodAttributeMapping"]] = relationship(
        "FoodAttributeMapping", back_populates="attribute", cascade="all, delete-orphan"
    )


class FoodAttributeMapping(Base):
    __tablename__ = "food_attribute_mappings"
    __table_args__ = (
        UniqueConstraint("food_id", "attribute_id", name="uq_food_attribute_pair"),
        Index("ix_food_attr_group", "food_id", "attribute_group"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    food_id: Mapped[int] = mapped_column(
        ForeignKey("foods.id", ondelete="CASCADE"), nullable=False, index=True
    )
    attribute_id: Mapped[int] = mapped_column(
        ForeignKey("food_attributes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    attribute_group: Mapped[str] = mapped_column(String(50), nullable=False)
    # FIXED | CUSTOMIZABLE | DERIVED_FROM_RECIPE | UNKNOWN
    source_type: Mapped[str] = mapped_column(String(40), default="FIXED", nullable=False)
    note: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    food: Mapped["Food"] = relationship("Food", back_populates="attribute_mappings")
    attribute: Mapped["FoodAttribute"] = relationship("FoodAttribute", back_populates="mappings")


class Ingredient(Base):
    __tablename__ = "ingredients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    slug: Mapped[str] = mapped_column(String(110), unique=True, nullable=False, index=True)
    is_vegetarian: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_vegan: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    food_links: Mapped[List["FoodIngredient"]] = relationship(
        "FoodIngredient", back_populates="ingredient", cascade="all, delete-orphan"
    )
    allergen_links: Mapped[List["IngredientAllergen"]] = relationship(
        "IngredientAllergen", back_populates="ingredient", cascade="all, delete-orphan"
    )


class FoodIngredient(Base):
    __tablename__ = "food_ingredients"
    __table_args__ = (
        UniqueConstraint("food_id", "ingredient_id", name="uq_food_ingredient"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    food_id: Mapped[int] = mapped_column(
        ForeignKey("foods.id", ondelete="CASCADE"), nullable=False, index=True
    )
    ingredient_id: Mapped[int] = mapped_column(
        ForeignKey("ingredients.id", ondelete="CASCADE"), nullable=False, index=True
    )
    is_main: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_removable: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    quantity_note: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    food: Mapped["Food"] = relationship("Food", back_populates="food_ingredients")
    ingredient: Mapped["Ingredient"] = relationship("Ingredient", back_populates="food_links")


class Allergen(Base):
    __tablename__ = "allergens"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(String(50), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    severity_note: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    ingredient_links: Mapped[List["IngredientAllergen"]] = relationship(
        "IngredientAllergen", back_populates="allergen", cascade="all, delete-orphan"
    )


class IngredientAllergen(Base):
    __tablename__ = "ingredient_allergens"
    __table_args__ = (
        UniqueConstraint("ingredient_id", "allergen_id", name="uq_ingredient_allergen"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ingredient_id: Mapped[int] = mapped_column(
        ForeignKey("ingredients.id", ondelete="CASCADE"), nullable=False, index=True
    )
    allergen_id: Mapped[int] = mapped_column(
        ForeignKey("allergens.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # CONFIRMED | POTENTIAL_TRACE
    certainty_level: Mapped[str] = mapped_column(String(40), default="CONFIRMED", nullable=False)

    ingredient: Mapped["Ingredient"] = relationship("Ingredient", back_populates="allergen_links")
    allergen: Mapped["Allergen"] = relationship("Allergen", back_populates="ingredient_links")


class FoodVariant(Base):
    __tablename__ = "food_variants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    food_id: Mapped[int] = mapped_column(
        ForeignKey("foods.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False)  # Ví dụ: Kích cỡ, Độ cay, Thêm topping
    is_required: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    allow_multiple: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    food: Mapped["Food"] = relationship("Food", back_populates="variants")
    options: Mapped[List["FoodVariantOption"]] = relationship(
        "FoodVariantOption", back_populates="variant", cascade="all, delete-orphan"
    )


class FoodVariantOption(Base):
    __tablename__ = "food_variant_options"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    variant_id: Mapped[int] = mapped_column(
        ForeignKey("food_variants.id", ondelete="CASCADE"), nullable=False, index=True
    )
    option_name: Mapped[str] = mapped_column(String(100), nullable=False)
    price_delta: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    is_available: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    variant: Mapped["FoodVariant"] = relationship("FoodVariant", back_populates="options")


class Cart(Base):
    __tablename__ = "carts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    session_key: Mapped[Optional[str]] = mapped_column(String(120), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow, nullable=False
    )

    user: Mapped[Optional["User"]] = relationship("User", back_populates="carts")
    items: Mapped[List["CartItem"]] = relationship(
        "CartItem", back_populates="cart", cascade="all, delete-orphan"
    )


class CartItem(Base):
    __tablename__ = "cart_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cart_id: Mapped[int] = mapped_column(
        ForeignKey("carts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    food_id: Mapped[int] = mapped_column(
        ForeignKey("foods.id", ondelete="CASCADE"), nullable=False, index=True
    )
    quantity: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    selected_options_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    unit_price_snapshot: Mapped[int] = mapped_column(Integer, nullable=False)
    note: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    cart: Mapped["Cart"] = relationship("Cart", back_populates="items")
    food: Mapped["Food"] = relationship("Food")


class Order(Base):
    __tablename__ = "orders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_code: Mapped[str] = mapped_column(String(50), unique=True, nullable=False, index=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    conversation_uid: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, index=True)
    recipient_name: Mapped[str] = mapped_column(String(120), nullable=False)
    recipient_phone: Mapped[str] = mapped_column(String(30), nullable=False)
    delivery_address: Mapped[str] = mapped_column(String(300), nullable=False)
    payment_method: Mapped[str] = mapped_column(
        String(50), default="COD", nullable=False
    )  # COD | DEMO_BANK_TRANSFER
    status: Mapped[str] = mapped_column(
        String(40), default="PENDING", nullable=False, index=True
    )  # PENDING | CONFIRMED | PREPARING | DELIVERING | COMPLETED | CANCELLED
    subtotal_amount: Mapped[int] = mapped_column(Integer, nullable=False)
    shipping_fee: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_amount: Mapped[int] = mapped_column(Integer, nullable=False)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow, nullable=False
    )

    user: Mapped[Optional["User"]] = relationship("User", back_populates="orders")
    items: Mapped[List["OrderItem"]] = relationship(
        "OrderItem", back_populates="order", cascade="all, delete-orphan"
    )


class OrderItem(Base):
    __tablename__ = "order_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[int] = mapped_column(
        ForeignKey("orders.id", ondelete="CASCADE"), nullable=False, index=True
    )
    food_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("foods.id", ondelete="SET NULL"), nullable=True, index=True
    )
    food_name_snapshot: Mapped[str] = mapped_column(String(150), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price: Mapped[int] = mapped_column(Integer, nullable=False)
    selected_options_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    subtotal: Mapped[int] = mapped_column(Integer, nullable=False)
    note: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    order: Mapped["Order"] = relationship("Order", back_populates="items")
    food: Mapped[Optional["Food"]] = relationship("Food")


class Review(Base):
    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    food_id: Mapped[int] = mapped_column(
        ForeignKey("foods.id", ondelete="CASCADE"), nullable=False, index=True
    )
    order_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("orders.id", ondelete="SET NULL"), nullable=True
    )
    rating: Mapped[int] = mapped_column(Integer, nullable=False)  # 1..5
    comment: Mapped[str] = mapped_column(Text, nullable=False)
    is_approved: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="reviews")
    food: Mapped["Food"] = relationship("Food", back_populates="reviews")


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_uid: Mapped[str] = mapped_column(
        String(100), unique=True, nullable=False, index=True
    )
    user_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    title: Mapped[str] = mapped_column(
        String(200), default="Cuộc trò chuyện tư vấn ẩm thực", nullable=False
    )
    dialogue_state_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    ai_mode_used: Mapped[str] = mapped_column(
        String(50), default="LOCAL_NLP_MODE", nullable=False
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow, nullable=False
    )

    user: Mapped[Optional["User"]] = relationship("User", back_populates="conversations")
    messages: Mapped[List["Message"]] = relationship(
        "Message", back_populates="conversation", cascade="all, delete-orphan"
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sender_role: Mapped[str] = mapped_column(String(20), nullable=False)  # USER | ASSISTANT
    content: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_content: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    detected_intent: Mapped[Optional[str]] = mapped_column(String(80), nullable=True, index=True)
    detected_entities_json: Mapped[Optional[str]] = mapped_column(Text, default="{}")
    referenced_food_ids_json: Mapped[Optional[str]] = mapped_column(Text, default="[]")
    rag_sources_json: Mapped[Optional[str]] = mapped_column(Text, default="[]")
    latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="messages")


class RagDocument(Base):
    __tablename__ = "rag_documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_code: Mapped[str] = mapped_column(String(80), unique=True, nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(
        String(60), nullable=False, index=True
    )  # POLICY | FAQ | ALLERGY_GUIDE | FOOD_STORY | ADMIN_DOC
    content: Mapped[str] = mapped_column(Text, nullable=False)
    is_approved: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    source_reference: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    updated_by: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow, nullable=False
    )


class ChatbotAnalytics(Base):
    __tablename__ = "chatbot_analytics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True, index=True
    )
    message_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("messages.id", ondelete="SET NULL"), nullable=True
    )
    intent: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    secondary_intents_json: Mapped[Optional[str]] = mapped_column(Text, default="[]")
    entities_json: Mapped[Optional[str]] = mapped_column(Text, default="{}")
    matched_food_ids_json: Mapped[Optional[str]] = mapped_column(Text, default="[]")
    is_fallback: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    has_grounded_evidence: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    response_time_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    ai_mode: Mapped[str] = mapped_column(String(50), default="LOCAL_NLP_MODE", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False, index=True)

