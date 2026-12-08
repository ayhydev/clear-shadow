import base64
from io import BytesIO

import cv2
import numpy as np
import pytest

from backend.app import create_app
from backend.models.loader import CHECKPOINT


@pytest.fixture(scope="module")
def client():
    if not CHECKPOINT.is_file():
        pytest.skip("Local STNet checkpoint missing")
    return create_app().test_client()


def test_invalid_upload(client):
    assert client.post("/api/process").status_code == 400
    response = client.post("/api/process", data={"image": (BytesIO(b"bad"), "a.png")})
    assert response.status_code == 400
    assert "error" in response.json


def test_large_upload(client):
    response = client.post("/api/process", data=b"x" * (10 * 1024 * 1024 + 1))
    assert response.status_code == 413


def test_process_png(client):
    image = np.full((20, 31, 3), 80, dtype=np.uint8)
    png = cv2.imencode(".png", image)[1].tobytes()
    response = client.post("/api/process", data={"image": (BytesIO(png), "a.png")})
    assert response.status_code == 200
    for key in ["mask", "result"]:
        encoded = base64.b64decode(response.json[key].split(",")[1])
        decoded = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_UNCHANGED)
        assert decoded.shape[:2] == image.shape[:2]
