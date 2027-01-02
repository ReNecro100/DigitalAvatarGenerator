import os

import pytest
import torch

def test_text_to_speech_empty_text_400(client):
    text = {"text": " "}

    response = client.post("/text_to_speech", data=text)

    assert response.status_code == 400

def test_text_to_speech_text_non_empty_test_200(client):
    text = {"text": "Я очень хороший человек"}

    response = client.post("/text_to_speech", data=text)

    assert response.status_code == 200, response.text

def test_create_avatar_correct_data_200(client):
    photo_path = "tests/assets/yes_face.jpg"
    text = "Добрый день, мои дорогие слушатели"

    with open(photo_path, "rb") as f:
        response = client.post(
            "/create_avatar",
            files={"photo": (os.path.basename(photo_path), f, "image/png")},
            data={"text": text},
        )

    assert response.status_code == 200, response.text