"""Add composite query indexes for jobs and documents.

Revision ID: 0002_composite_indexes
Revises: 0001_initial
Create Date: 2026-12-05
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0002_composite_indexes"
down_revision: Union[str, None] = "0001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_index(
        "ix_uploaded_docs_user_created",
        "uploaded_documents",
        ["user_id", "created_at"],
    )
    op.create_index(
        "ix_translation_jobs_user_created",
        "translation_jobs",
        ["user_id", "created_at"],
    )
    op.create_index(
        "ix_translation_jobs_status_created",
        "translation_jobs",
        ["status", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_translation_jobs_status_created", table_name="translation_jobs")
    op.drop_index("ix_translation_jobs_user_created", table_name="translation_jobs")
    op.drop_index("ix_uploaded_docs_user_created", table_name="uploaded_documents")
