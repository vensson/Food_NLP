"""Admin API Routers (15 management capabilities including CRUD, Analytics, RAG Docs, and NLP Evaluation metrics)."""
import json
import os
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from backend.app.db.session import get_db
from backend.app.models.entities import (
    Food, FoodCategory, Order, User, Review, RagDocument, ChatbotAnalytics, Conversation
)
from backend.app.core.security import get_current_admin
from backend.app.repositories.food_repo import FoodRepository

router = APIRouter(prefix="/admin", tags=["Admin Management"])


@router.get("/dashboard/summary")
def get_dashboard_summary(admin: User = Depends(get_current_admin), db: Session = Depends(get_db)):
    total_foods = db.query(Food).count()
    total_orders = db.query(Order).count()
    total_users = db.query(User).count()
    total_convs = db.query(Conversation).count()

    recent_orders = db.query(Order).order_by(Order.created_at.desc()).limit(5).all()
    intent_stats = db.query(ChatbotAnalytics.intent).all()
    from collections import Counter
    intent_counts = Counter([i[0] for i in intent_stats])

    return {
        "stats": {
            "total_foods": total_foods,
            "total_orders": total_orders,
            "total_users": total_users,
            "total_conversations": total_convs,
        },
        "intent_distribution": [{"intent": k, "count": v} for k, v in intent_counts.most_common(10)],
        "recent_orders": [
            {
                "order_code": o.order_code,
                "customer": o.recipient_name,
                "amount": o.total_amount,
                "status": o.status,
                "created_at": o.created_at
            }
            for o in recent_orders
        ]
    }


@router.put("/foods/{food_id}/toggle-availability")
def toggle_availability(food_id: int, admin: User = Depends(get_current_admin), db: Session = Depends(get_db)):
    food = db.query(Food).filter(Food.id == food_id).first()
    if not food:
        raise HTTPException(status_code=404, detail="Món ăn không tồn tại.")
    food.is_available = not food.is_available
    db.commit()
    return {"message": f"Đã cập nhật trạng thái món {food.name} thành: {'Còn hàng' if food.is_available else 'Tạm hết'}"}


@router.put("/foods/{food_id}/price")
def update_food_price(food_id: int, new_price: int = Query(gt=0), admin: User = Depends(get_current_admin), db: Session = Depends(get_db)):
    food = db.query(Food).filter(Food.id == food_id).first()
    if not food:
        raise HTTPException(status_code=404, detail="Món ăn không tồn tại.")
    food.price = new_price
    db.commit()
    return {"message": f"Đã cập nhật giá món {food.name} thành {new_price:,} đồng."}


@router.get("/orders")
def get_admin_orders(admin: User = Depends(get_current_admin), db: Session = Depends(get_db)):
    orders = db.query(Order).order_by(Order.created_at.desc()).limit(50).all()
    return [
        {
            "id": o.id,
            "order_code": o.order_code,
            "recipient_name": o.recipient_name,
            "recipient_phone": o.recipient_phone,
            "delivery_address": o.delivery_address,
            "status": o.status,
            "total_amount": o.total_amount,
            "created_at": o.created_at,
            "items": [
                {"name": i.food_name_snapshot, "quantity": i.quantity, "subtotal": i.subtotal}
                for i in o.items
            ]
        }
        for o in orders
    ]


@router.put("/orders/{order_id}/status")
def update_order_status(order_id: int, status: str = Query(...), admin: User = Depends(get_current_admin), db: Session = Depends(get_db)):
    order = db.query(Order).filter(Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Đơn hàng không tồn tại.")
    order.status = status
    db.commit()
    return {"message": f"Cập nhật trạng thái đơn #{order.order_code} thành: {status}"}


@router.get("/rag-documents")
def get_rag_documents(admin: User = Depends(get_current_admin), db: Session = Depends(get_db)):
    return db.query(RagDocument).all()


@router.get("/nlp-evaluation")
def get_nlp_evaluation(admin: User = Depends(get_current_admin)):
    metrics_file = "models/evaluation_metrics.json"
    if os.path.exists(metrics_file):
        with open(metrics_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"message": "Chưa có báo cáo đánh giá mô hình. Vui lòng chạy script huấn luyện."}

