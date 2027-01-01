import pytest
from fastapi.testclient import TestClient
from api import app, creator

@pytest.fixture(scope="session")
def pipeline():
    """Возвращает инициализированный экземпляр DigitalAvatarPipeline один раз на всю сессию тестов."""
    return creator

@pytest.fixture(scope="session")
def client():
    """Возвращает тестовый клиент FastAPI для проверки эндпоинтов без запуска сервера."""
    return TestClient(app)
