"""Configuration module for SmartFood AI."""
import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[3]
load_dotenv(ROOT_DIR / ".env")


class Settings:
    APP_NAME: str = os.getenv("APP_NAME", "SmartFood AI — Hệ thống Chatbot Tư vấn Ẩm thực")
    APP_ENV: str = os.getenv("APP_ENV", "development")
    DEBUG: bool = os.getenv("DEBUG", "true").lower() == "true"
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))

    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "mysql+mysqlconnector://smartfood_user:smartfood_pass@localhost:3306/smartfood_db",
    )
    SQLITE_FALLBACK_URL: str = os.getenv(
        "SQLITE_FALLBACK_URL",
        f"sqlite:///{(ROOT_DIR / 'smartfood.db').as_posix()}",
    )
    AUTO_FALLBACK_SQLITE: bool = os.getenv("AUTO_FALLBACK_SQLITE", "true").lower() == "true"

    JWT_SECRET_KEY: str = os.getenv(
        "JWT_SECRET_KEY", "change_this_secret_key_in_production_smartfood_ai_2026_nlp"
    )
    JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))

    CORS_ORIGINS: List[str] = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
        ).split(",")
        if origin.strip()
    ]

    AI_MODE: str = os.getenv("AI_MODE", "auto")  # auto, local, llm_rag, rasa
    USE_RASA: str = os.getenv("USE_RASA", "auto").strip().lower()  # auto, true, false
    RASA_SERVER_URL: str = os.getenv(
        "RASA_SERVER_URL", "http://localhost:5005/webhooks/rest/webhook"
    ).strip()
    NLP_INTENT_MODEL_TYPE: str = os.getenv("NLP_INTENT_MODEL_TYPE", "baseline_svm")
    NLP_NER_MODEL_TYPE: str = os.getenv("NLP_NER_MODEL_TYPE", "hybrid")

    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

    SEED_ADMIN_EMAIL: str = os.getenv("SEED_ADMIN_EMAIL", "admin@smartfood.vn")
    SEED_ADMIN_PASSWORD: str = os.getenv("SEED_ADMIN_PASSWORD", "Admin@123456")
    SEED_CUSTOMER_EMAIL: str = os.getenv("SEED_CUSTOMER_EMAIL", "khachhang@smartfood.vn")
    SEED_CUSTOMER_PASSWORD: str = os.getenv("SEED_CUSTOMER_PASSWORD", "Khach@123456")

    @property
    def has_llm_api_key(self) -> bool:
        return bool(self.GEMINI_API_KEY or self.OPENAI_API_KEY)

    @property
    def active_ai_mode(self) -> str:
        if self.AI_MODE == "local":
            return "LOCAL_NLP_MODE"
        if self.AI_MODE in ("llm_rag", "auto") and self.has_llm_api_key:
            return "LLM_RAG_MODE"
        return "LOCAL_NLP_MODE"


settings = Settings()

