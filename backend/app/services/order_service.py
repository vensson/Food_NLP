"""Cart, Order, and Review database services."""
import json
import uuid
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from fastapi import HTTPException
from backend.app.models.entities import (
    Cart, CartItem, Order, OrderItem, Food, Review, User
)


class CartService:
    @staticmethod
    def get_or_create_cart(db: Session, user_id: Optional[int], session_key: Optional[str]) -> Cart:
        cart = None
        if user_id:
            cart = db.query(Cart).filter(Cart.user_id == user_id).first()
        elif session_key:
            cart = db.query(Cart).filter(Cart.session_key == session_key).first()

        if not cart:
            cart = Cart(user_id=user_id, session_key=session_key or str(uuid.uuid4()))
            db.add(cart)
            db.commit()
            db.refresh(cart)
        return cart

    @classmethod
    def get_cart_response(cls, db: Session, cart: Cart) -> Dict[str, Any]:
        items_out = []
        total = 0
        total_items = 0

        for item in cart.items:
            food = item.food
            if not food:
                continue
            subtotal = item.unit_price_snapshot * item.quantity
            total += subtotal
            total_items += item.quantity
            items_out.append({
                "id": item.id,
                "food_id": food.id,
                "name": food.name,
                "image_url": food.image_url,
                "quantity": item.quantity,
                "unit_price": item.unit_price_snapshot,
                "subtotal": subtotal,
                "note": item.note
            })

        return {
            "items": items_out,
            "total_amount": total,
            "total_items": total_items
        }

    @classmethod
    def add_item(
        cls,
        db: Session,
        cart: Cart,
        food_id: int,
        quantity: int = 1,
        selected_options: Optional[List[Dict[str, Any]]] = None,
        note: Optional[str] = None
    ) -> Dict[str, Any]:
        food = db.query(Food).filter(Food.id == food_id).first()
        if not food:
            raise HTTPException(status_code=404, detail="Món ăn không tồn tại.")
        if not food.is_available:
            raise HTTPException(status_code=400, detail=f"Món {food.name} hiện đang tạm hết, không thể thêm vào giỏ hàng.")

        existing = db.query(CartItem).filter(CartItem.cart_id == cart.id, CartItem.food_id == food.id).first()
        if existing:
            existing.quantity += quantity
        else:
            new_item = CartItem(
                cart_id=cart.id,
                food_id=food.id,
                quantity=quantity,
                unit_price_snapshot=food.price,
                selected_options_json=json.dumps(selected_options or []),
                note=note
            )
            db.add(new_item)

        db.commit()
        db.refresh(cart)
        return cls.get_cart_response(db, cart)

    @classmethod
    def remove_item(cls, db: Session, cart: Cart, food_id: int, quantity: Optional[int] = None) -> Dict[str, Any]:
        existing = db.query(CartItem).filter(CartItem.cart_id == cart.id, CartItem.food_id == food_id).first()
        if existing:
            if quantity and existing.quantity > quantity:
                existing.quantity -= quantity
            else:
                db.delete(existing)
            db.commit()
            db.refresh(cart)
        return cls.get_cart_response(db, cart)


class OrderService:
    @staticmethod
    def create_order_from_cart(
        db: Session,
        cart: Cart,
        recipient_name: str,
        recipient_phone: str,
        delivery_address: str,
        payment_method: str = "COD",
        note: Optional[str] = None,
        conversation_uid: Optional[str] = None
    ) -> Order:
        if not cart.items:
            raise HTTPException(status_code=400, detail="Giỏ hàng trống, không thể tạo đơn hàng.")

        subtotal = 0
        for item in cart.items:
            food = item.food
            if not food or not food.is_available:
                raise HTTPException(status_code=400, detail=f"Món {food.name if food else ''} không khả dụng.")
            subtotal += food.price * item.quantity

        shipping_fee = 0 if subtotal >= 150000 else 15000
        total_amount = subtotal + shipping_fee
        order_code = f"SF{uuid.uuid4().hex[:8].upper()}"

        order = Order(
            order_code=order_code,
            user_id=cart.user_id,
            conversation_uid=conversation_uid,
            recipient_name=recipient_name,
            recipient_phone=recipient_phone,
            delivery_address=delivery_address,
            payment_method=payment_method,
            status="PENDING",
            subtotal_amount=subtotal,
            shipping_fee=shipping_fee,
            total_amount=total_amount,
            note=note
        )
        db.add(order)
        db.flush()

        for item in cart.items:
            order_item = OrderItem(
                order_id=order.id,
                food_id=item.food_id,
                food_name_snapshot=item.food.name,
                quantity=item.quantity,
                unit_price=item.food.price,
                selected_options_json=item.selected_options_json,
                subtotal=item.food.price * item.quantity,
                note=item.note
            )
            db.add(order_item)

        # Clear cart after creating order
        for item in list(cart.items):
            db.delete(item)

        db.commit()
        db.refresh(order)
        return order

