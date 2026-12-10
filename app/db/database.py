from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.core.config import settings


class Base(DeclarativeBase):
    pass


def _create_engine():
    url = settings.DATABASE_URL
    if url.startswith("sqlite"):
        eng = create_engine(
            url,
            connect_args={"check_same_thread": False, "timeout": 30},
            pool_pre_ping=True,
        )

        @event.listens_for(eng, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=30000")
            cursor.execute("PRAGMA temp_store=MEMORY")
            cursor.execute("PRAGMA cache_size=-16000")
            try:
                cursor.execute("PRAGMA mmap_size=67108864")
            except Exception:
                pass
            cursor.close()

        return eng

    return create_engine(
        url,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
        pool_recycle=1800,
    )


engine = _create_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create database tables, apply lightweight upgrades/indexes, and seed demo admin user."""
    from sqlalchemy import inspect, text
    from app.db import models  # noqa: F401
    from app.core.security import hash_password

    Base.metadata.create_all(bind=engine)

    # Ensure new columns and composite indexes exist on pre-existing databases
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        if "users" in tables:
            user_cols = {c["name"] for c in inspector.get_columns("users")}
            with engine.begin() as conn:
                if "full_name" not in user_cols:
                    conn.execute(text("ALTER TABLE users ADD COLUMN full_name VARCHAR(160)"))
                if "avatar_url" not in user_cols:
                    conn.execute(text("ALTER TABLE users ADD COLUMN avatar_url VARCHAR(500)"))
                if "auth_provider" not in user_cols:
                    conn.execute(
                        text("ALTER TABLE users ADD COLUMN auth_provider VARCHAR(32) NOT NULL DEFAULT 'local'")
                    )
                if "google_sub" not in user_cols:
                    conn.execute(text("ALTER TABLE users ADD COLUMN google_sub VARCHAR(128)"))
            user_indexes = {idx["name"] for idx in inspector.get_indexes("users")}
            with engine.begin() as conn:
                if "ix_users_google_sub" not in user_indexes:
                    conn.execute(
                        text(
                            "CREATE UNIQUE INDEX IF NOT EXISTS ix_users_google_sub "
                            "ON users (google_sub)"
                        )
                    )
                if "ix_users_email" not in user_indexes:
                    conn.execute(
                        text(
                            "CREATE INDEX IF NOT EXISTS ix_users_email "
                            "ON users (email)"
                        )
                    )
        if "translation_jobs" in tables:
            cols = {c["name"] for c in inspector.get_columns("translation_jobs")}
            if "checkpoint_data" not in cols:
                col_type = "JSON" if not settings.DATABASE_URL.startswith("sqlite") else "TEXT"
                with engine.begin() as conn:
                    conn.execute(
                        text(f"ALTER TABLE translation_jobs ADD COLUMN checkpoint_data {col_type}")
                    )
            if "custom_instructions" not in cols:
                with engine.begin() as conn:
                    conn.execute(
                        text("ALTER TABLE translation_jobs ADD COLUMN custom_instructions TEXT")
                    )
            if "comic_options" not in cols:
                col_type = "JSON" if not settings.DATABASE_URL.startswith("sqlite") else "TEXT"
                with engine.begin() as conn:
                    conn.execute(
                        text(f"ALTER TABLE translation_jobs ADD COLUMN comic_options {col_type}")
                    )
            job_indexes = {idx["name"] for idx in inspector.get_indexes("translation_jobs")}
            with engine.begin() as conn:
                if "ix_translation_jobs_user_created" not in job_indexes:
                    conn.execute(
                        text(
                            "CREATE INDEX IF NOT EXISTS ix_translation_jobs_user_created "
                            "ON translation_jobs (user_id, created_at)"
                        )
                    )
                if "ix_translation_jobs_status_created" not in job_indexes:
                    conn.execute(
                        text(
                            "CREATE INDEX IF NOT EXISTS ix_translation_jobs_status_created "
                            "ON translation_jobs (status, created_at)"
                        )
                    )
        if "uploaded_documents" in tables:
            doc_cols = {c["name"] for c in inspector.get_columns("uploaded_documents")}
            if "analysis_summary" not in doc_cols:
                col_type = "JSON" if not settings.DATABASE_URL.startswith("sqlite") else "TEXT"
                with engine.begin() as conn:
                    conn.execute(
                        text(f"ALTER TABLE uploaded_documents ADD COLUMN analysis_summary {col_type}")
                    )
            doc_indexes = {idx["name"] for idx in inspector.get_indexes("uploaded_documents")}
            if "ix_uploaded_docs_user_created" not in doc_indexes:
                with engine.begin() as conn:
                    conn.execute(
                        text(
                            "CREATE INDEX IF NOT EXISTS ix_uploaded_docs_user_created "
                            "ON uploaded_documents (user_id, created_at)"
                        )
                    )
    except Exception:
        pass

    if settings.DEMO_ADMIN_ENABLED:
        with SessionLocal() as db:
            existing = (
                db.query(models.User)
                .filter(models.User.username == settings.DEMO_ADMIN_USERNAME)
                .first()
            )
            if not existing:
                admin_user = models.User(
                    username=settings.DEMO_ADMIN_USERNAME,
                    email="admin@aidoc.local",
                    hashed_password=hash_password(settings.DEMO_ADMIN_PASSWORD),
                    is_active=True,
                )
                db.add(admin_user)
                db.commit()
