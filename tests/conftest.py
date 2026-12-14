import pytest

from src import config


def _model_available() -> bool:
    return config.MODEL_PATH.exists()


requires_model = pytest.mark.skipif(
    not _model_available(), reason="Trained model missing: run `python -m src.train` first"
)
