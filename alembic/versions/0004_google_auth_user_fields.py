"""Add Google auth profile and provider fields to users.

Revision ID: 0004_google_auth_user_fields
Revises: 0003_custom_instructions
Create Date: 2026-12-07
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0004_google_auth_user_fields"
down_revision: Union[str, None] = "0003_custom_instructions"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("users") as batch_op:
        batch_op.add_column(sa.Column("full_name", sa.String(length=160), nullable=True))
        batch_op.add_column(sa.Column("avatar_url", sa.String(length=500), nullable=True))
        batch_op.add_column(
            sa.Column(
                "auth_provider",
                sa.String(length=32),
                nullable=False,
                server_default="local",
            )
        )
        batch_op.add_column(sa.Column("google_sub", sa.String(length=128), nullable=True))
    op.create_index("ix_users_google_sub", "users", ["google_sub"], unique=True)
    op.create_index("ix_users_email", "users", ["email"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_users_email", table_name="users")
    op.drop_index("ix_users_google_sub", table_name="users")
    with op.batch_alter_table("users") as batch_op:
        batch_op.drop_column("google_sub")
        batch_op.drop_column("auth_provider")
        batch_op.drop_column("avatar_url")
        batch_op.drop_column("full_name")
