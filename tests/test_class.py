import pytest
import torch

def test_synthesize_empty_text_value_error(pipeline):
    """Проверка выброса ValueError при передаче строки из пробелов."""
    # Arrange
    text = " "

    # Act & Assert
    with pytest.raises(ValueError):
        pipeline.synthesize(text)

def test_synthesize_non_empty_text_success(pipeline):
    """Проверка успешного синтеза речи и возврата тензора и байтов аудио."""
    # Arrange
    text = "Добрый вечер, эй полегче, пусть он длится бесконечно"

    # Act
    output = pipeline.synthesize(text)

    # Assert
    assert isinstance(output["waveform"], torch.Tensor)
    assert output["waveform"].numel() > 0
    assert isinstance(output["audio"], bytes)
    assert len(output["audio"]) > 0

def test_photo_prep_no_face_photo_value_error(pipeline):
    #Arrange
    photo_path = "tests/assets/no_face.jpg"

    # Act & Assert
    with pytest.raises(ValueError):
        pipeline.photo_prep(photo_path)

def test_photo_prep_photo_with_face_success(pipeline):
    photo_path = "tests/assets/yes_face.jpg"

    face_output = pipeline.photo_prep(photo_path)

    assert isinstance(face_output, torch.Tensor)
    assert face_output.numel() > 0

def test_create_avatar_video(pipeline):
    photo_path = "tests/assets/yes_face.jpg"
    text = "Добрый день, мои дорогие слушатели"

    output = pipeline.create_avatar_video(photo_path, text)

    assert isinstance(output, bytes)
    assert len(output) > 0