"""Initial 21-table normalized schema for SmartFood AI.

Revision ID: 001_initial_schema
Revises: 
Create Date: 2026-11-06 20:35:00
"""
from typing import Sequence, Union
from alembic import op
from backend.app.db.session import Base
import backend.app.models  # noqa: F401

revision: str = "001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind)


def downgrade() -> None:
    bind = op.get_bind()
    Base.metadata.drop_all(bind=bind)

