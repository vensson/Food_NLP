"""API Routers for Chatbot AI interaction."""
from typing import Optional
from fastapi import APIRouter, Depends, Header
from sqlalchemy.orm import Session
from backend.app.db.session import get_db
from backend.app.models.entities import User
from backend.app.core.security import get_optional_current_user
from backend.app.services.chatbot_service import ChatbotService
from backend.app.schemas.api_schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["AI Chatbot"])
chatbot_instance = ChatbotService()


@router.post("", response_model=ChatResponse)
def chat_with_bot(
    req: ChatRequest,
    session_key: Optional[str] = Header(None, alias="X-Session-Key"),
    user: Optional[User] = Depends(get_optional_current_user),
    db: Session = Depends(get_db)
):
    key = req.session_key or session_key
    res = chatbot_instance.process_message(
        db,
        raw_message=req.message,
        conversation_uid=req.conversation_uid,
        user=user,
        session_key=key
    )
    return res

