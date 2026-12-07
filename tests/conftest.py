"""Pytest fixtures isolating database, uploads, and outputs from the workspace."""
import os
import tempfile
from pathlib import Path

_TEST_ROOT = Path(tempfile.mkdtemp(prefix="aidoc_test_"))
(_TEST_ROOT / "uploads").mkdir(parents=True, exist_ok=True)
(_TEST_ROOT / "outputs").mkdir(parents=True, exist_ok=True)

os.environ["DATABASE_URL"] = f"sqlite:///{(_TEST_ROOT / 'test_aidoc.db').as_posix()}"
os.environ["UPLOAD_DIR"] = str(_TEST_ROOT / "uploads")
os.environ["OUTPUT_DIR"] = str(_TEST_ROOT / "outputs")
os.environ["SECRET_KEY"] = "test-secret-key-at-least-32-bytes-long"
os.environ["USE_CELERY"] = "False"
