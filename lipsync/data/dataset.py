import os
import glob
import random
import cv2
import torch
import torchaudio
from torch.utils.data import Dataset
import scipy.io.wavfile as wavfile

class GridLipSyncDataset(Dataset):
    def __init__(self, processed_dir: str):
        self.clip_dirs = [
            d for d in glob.glob(os.path.join(processed_dir, "*"))
            if os.path.isdir(d)
               and os.path.exists(os.path.join(d, "audio.wav"))
               and len(glob.glob(os.path.join(d, "*.jpg"))) >= 10
        ]

        # Параметры мел-спектрограммы: 16000 Гц / hop_length 200 = 80 кадров в секунду (3.2 мел-кадра на 1 видеокадр 25 FPS)
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,
            n_fft=800,
            win_length=800,
            hop_length=200,
            n_mels=80,
            f_min=55.0,
            f_max=7600.0
        )

    def __len__(self) -> int:
        return len(self.clip_dirs)

    def _load_image(self, path: str) -> torch.Tensor:
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Нормализация в [0, 1] и перевод в [C, H, W]
        return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

    def __getitem__(self, idx: int):
        clip_dir = self.clip_dirs[idx]
        frame_paths = sorted(glob.glob(os.path.join(clip_dir, "*.jpg")))
        num_frames = len(frame_paths)

        # Выбираем случайный целевой кадр (отступаем от краёв, чтобы хватило аудиоконтекста)
        target_idx = random.randint(3, num_frames - 4)
        # Выбираем случайный эталонный кадр из того же видео
        ref_idx = random.randint(0, num_frames - 1)

        target_img = self._load_image(frame_paths[target_idx])  # [3, 128, 128]
        ref_img = self._load_image(frame_paths[ref_idx])        # [3, 128, 128]

        # Создаём замаскированное лицо: зануляем нижнюю половину (строки с 64 по 128)
        masked_img = target_img.clone()
        masked_img[:, 64:, :] = 0.0

        # Конкатенируем [masked_img, ref_img] -> [6, 128, 128]
        face_input = torch.cat([masked_img, ref_img], dim=0)

        # Загружаем аудио и строим логарифмическую мел-спектрограмму
        # Внутри __getitem__ вместо torchaudio.load:
        _, audio_np = wavfile.read(os.path.join(clip_dir, "audio.wav"))
        # Нормализуем int16 [-32768, 32767] в float32 [-1.0, 1.0] и добавляем размерность канала [1, T]
        waveform = torch.from_numpy(audio_np).float().unsqueeze(0) / 32768.0
        mel = self.mel_transform(waveform)
        mel = torch.log(torch.clamp(mel, min=1e-5))  # [1, 80, Total_Mel_Steps]

        # Вычисляем центр окна в мел-спектрограмме для target_idx (при 25 FPS и 80 mel/sec коэффициент = 3.2)
        mel_center = int(target_idx * 3.2)
        start_step = max(0, mel_center - 8)
        mel_crop = mel[:, :, start_step:start_step + 16]

        # Если окно на краю оказалось короче 16 шагов — добиваем нулями справа
        if mel_crop.shape[2] < 16:
            pad_size = 16 - mel_crop.shape[2]
            mel_crop = torch.nn.functional.pad(mel_crop, (0, pad_size))

        return mel_crop, face_input, target_img
