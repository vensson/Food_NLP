"""FastAPI Application Main Entry Point."""
import os
import sys
from pathlib import Path

# Add project root directory to sys.path so 'backend' and 'nlp' packages resolve everywhere
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.core.config import settings
from backend.app.api.routers.auth_router import router as auth_router
from backend.app.api.routers.food_router import router as food_router
from backend.app.api.routers.cart_order_router import router as cart_router, orders_router
from backend.app.api.routers.chat_router import router as chat_router
from backend.app.api.routers.admin_router import router as admin_router

app = FastAPI(
    title=settings.APP_NAME,
    description="Hệ thống Backend RESTful API & AI Chatbot tư vấn ẩm thực thông minh ứng dụng NLP",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router, prefix="/api")
app.include_router(food_router, prefix="/api")
app.include_router(cart_router, prefix="/api")
app.include_router(orders_router, prefix="/api")
app.include_router(chat_router, prefix="/api")
app.include_router(admin_router, prefix="/api")


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "active_ai_mode": settings.active_ai_mode,
        "has_llm_key": settings.has_llm_api_key,
    }

