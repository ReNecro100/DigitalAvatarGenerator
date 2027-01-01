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
