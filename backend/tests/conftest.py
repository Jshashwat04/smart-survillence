import pytest

from app.core.config import settings


@pytest.fixture(autouse=True)
def isolated_feedback_dataset(tmp_path, monkeypatch):
    """Tests must never write frames into the real training-data folder."""
    monkeypatch.setattr(settings, "FEEDBACK_DATASET_DIR", str(tmp_path / "feedback_dataset"))
