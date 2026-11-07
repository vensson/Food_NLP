"""API Routers for Cart and Orders."""
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Header
from sqlalchemy.orm import Session
from backend.app.db.session import get_db
from backend.app.models.entities import User, Order
from backend.app.core.security import get_optional_current_user, get_current_user
from backend.app.services.order_service import CartService, OrderService
from backend.app.schemas.api_schemas import (
    CartItemAddRequest, CartResponse, OrderCreateRequest, OrderResponse
)
import json

router = APIRouter(prefix="/cart", tags=["Cart & Orders"])


@router.get("", response_model=CartResponse)
def get_cart(
    session_key: Optional[str] = Header(None, alias="X-Session-Key"),
    user: Optional[User] = Depends(get_optional_current_user),
    db: Session = Depends(get_db)
):
    cart = CartService.get_or_create_cart(db, user.id if user else None, session_key)
    return CartService.get_cart_response(db, cart)


@router.post("/items", response_model=CartResponse)
def add_to_cart(
    req: CartItemAddRequest,
    session_key: Optional[str] = Header(None, alias="X-Session-Key"),
    user: Optional[User] = Depends(get_optional_current_user),
    db: Session = Depends(get_db)
):
    cart = CartService.get_or_create_cart(db, user.id if user else None, session_key)
    return CartService.add_item(db, cart, req.food_id, req.quantity, req.selected_options, req.note)


@router.delete("/items/{food_id}", response_model=CartResponse)
def remove_from_cart(
    food_id: int,
    session_key: Optional[str] = Header(None, alias="X-Session-Key"),
    user: Optional[User] = Depends(get_optional_current_user),
    db: Session = Depends(get_db)
):
    cart = CartService.get_or_create_cart(db, user.id if user else None, session_key)
    return CartService.remove_item(db, cart, food_id)


# Orders Router
orders_router = APIRouter(prefix="/orders", tags=["Orders"])


@orders_router.post("", response_model=OrderResponse)
def create_order(
    req: OrderCreateRequest,
    session_key: Optional[str] = Header(None, alias="X-Session-Key"),
    user: Optional[User] = Depends(get_optional_current_user),
    db: Session = Depends(get_db)
):
    cart = CartService.get_or_create_cart(db, user.id if user else None, session_key)
    order = OrderService.create_order_from_cart(
        db, cart,
        recipient_name=req.recipient_name,
        recipient_phone=req.recipient_phone,
        delivery_address=req.delivery_address,
        payment_method=req.payment_method,
        note=req.note,
        conversation_uid=req.conversation_uid
    )
    items_out = [
        {
            "food_name": item.food_name_snapshot,
            "quantity": item.quantity,
            "unit_price": item.unit_price,
            "subtotal": item.subtotal
        }
        for item in order.items
    ]
    return {
        "id": order.id,
        "order_code": order.order_code,
        "status": order.status,
        "subtotal_amount": order.subtotal_amount,
        "shipping_fee": order.shipping_fee,
        "total_amount": order.total_amount,
        "recipient_name": order.recipient_name,
        "recipient_phone": order.recipient_phone,
        "delivery_address": order.delivery_address,
        "created_at": order.created_at,
        "items": items_out
    }


@orders_router.get("", response_model=List[OrderResponse])
def get_user_orders(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    orders = db.query(Order).filter(Order.user_id == user.id).order_by(Order.created_at.desc()).all()
    out = []
    for o in orders:
        items_out = [
            {"food_name": i.food_name_snapshot, "quantity": i.quantity, "unit_price": i.unit_price, "subtotal": i.subtotal}
            for i in o.items
        ]
        out.append({
            "id": o.id,
            "order_code": o.order_code,
            "status": o.status,
            "subtotal_amount": o.subtotal_amount,
            "shipping_fee": o.shipping_fee,
            "total_amount": o.total_amount,
            "recipient_name": o.recipient_name,
            "recipient_phone": o.recipient_phone,
            "delivery_address": o.delivery_address,
            "created_at": o.created_at,
            "items": items_out
        })
    return out

