import os
import pandas as pd
import scipy.io.wavfile as wavfile
import torch
import torchaudio
from torch.utils.data import Dataset

# Словарь символов: padding (0), спецсимволы, русский алфавит + знак ударения '+'
SYMBOLS = ["_", "~", " ", "!", ",", "-", ".", "?", "+"] + list("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}

def text_to_sequence(text: str) -> torch.Tensor:
    text = text.lower().strip()
    ids = [SYMBOL_TO_ID[ch] for ch in text if ch in SYMBOL_TO_ID]
    ids.append(SYMBOL_TO_ID["~"])  # Маркер конца предложения (EOS)
    return torch.tensor(ids, dtype=torch.long)

class RuslanTTSDataset(Dataset):
    def __init__(self, data_dir: str, sample_rate: int = 22050):
        self.data_dir = data_dir
        self.df = pd.read_csv(os.path.join(data_dir, "metadata.csv"), sep="|")
        self.sample_rate = sample_rate
        # Стандартные параметры Tacotron2 из документации torchaudio
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,
            win_length=1024,
            hop_length=256,
            n_mels=80,
            f_min=0.0,
            f_max=8000.0,
            power=1.0,
            norm="slaney",
            mel_scale="slaney"
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        wav_path = os.path.join(self.data_dir, "wavs", row["wav"])

        # Читаем через scipy, чтобы не падать на torchcodec
        sr, audio_np = wavfile.read(wav_path)
        if audio_np.dtype == "int16":
            waveform = torch.from_numpy(audio_np).float() / 32768.0
        else:
            waveform = torch.from_numpy(audio_np).float()

        if waveform.ndim > 1:
            waveform = waveform.mean(dim=1)
        waveform = waveform.unsqueeze(0)  # [1, T]

        if sr != self.sample_rate:
            waveform = torchaudio.transforms.Resample(sr, self.sample_rate)(waveform)

        mel = self.mel_transform(waveform).squeeze(0)  # [80, Mel_Len]
        mel = torch.log(torch.clamp(mel, min=1e-5))

        text_seq = text_to_sequence(str(row["text"]))
        return text_seq, mel

def tacotron2_collate_fn(batch):
    """Выравнивает тексты и спектрограммы в батче по максимальной длине."""
    # Сортируем по убыванию длины текста
    batch.sort(key=lambda x: len(x[0]), reverse=True)

    text_lengths = torch.tensor([len(x[0]) for x in batch], dtype=torch.long)
    max_text_len = text_lengths[0].item()

    mel_lengths = torch.tensor([x[1].shape[1] for x in batch], dtype=torch.long)
    max_mel_len = max(mel_lengths).item()

    text_padded = torch.zeros((len(batch), max_text_len), dtype=torch.long)
    mel_padded = torch.zeros((len(batch), 80, max_mel_len), dtype=torch.float32)
    gate_padded = torch.zeros((len(batch), max_mel_len), dtype=torch.float32)

    for i, (text, mel) in enumerate(batch):
        text_padded[i, :len(text)] = text
        mel_len = mel.shape[1]
        mel_padded[i, :, :mel_len] = mel
        # Единицы с конца аудио сигнализируют стоп-токену завершить генерацию
        gate_padded[i, mel_len - 1:] = 1.0

    return text_padded, text_lengths, mel_padded, mel_lengths, gate_padded
