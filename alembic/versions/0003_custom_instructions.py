"""Add custom_instructions and analysis_summary columns.

Revision ID: 0003_custom_instructions
Revises: 0002_composite_indexes
Create Date: 2026-12-05
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0003_custom_instructions"
down_revision: Union[str, None] = "0002_composite_indexes"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("uploaded_documents") as batch_op:
        batch_op.add_column(sa.Column("analysis_summary", sa.JSON(), nullable=True))
    with op.batch_alter_table("translation_jobs") as batch_op:
        batch_op.add_column(sa.Column("custom_instructions", sa.Text(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("translation_jobs") as batch_op:
        batch_op.drop_column("custom_instructions")
    with op.batch_alter_table("uploaded_documents") as batch_op:
        batch_op.drop_column("analysis_summary")
