import os
import subprocess
import cv2
import numpy as np
import torch
import torchaudio
import imageio_ffmpeg

from tts.tts_infer import AvatarTTS
from lipsync.train.model import Wav2Lip128
# ЗАМЕНИ НА СВОЙ ИМПОРТ U-GAT-IT:
from train.models.generator import ResnetGenerator

class DigitalAvatarPipeline:
    """Сквозной пайплайн генерации говорящего аниме-аватара из фото и текста."""

    def __init__(self, tts_weights: str, lipsync_weights: str, ugatit_weights: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Инициализация TTS
        self.tts = AvatarTTS(weights_path=tts_weights, device=str(self.device))

        # 2. Инициализация Wav2Lip128
        self.lipsync = Wav2Lip128().to(self.device)
        self.lipsync.load_state_dict(torch.load(lipsync_weights, map_location=self.device))
        self.lipsync.eval()

        # 3. Инициализация U-GAT-IT (6 блоков, 128x128)
        self.ugatit = ResnetGenerator(input_nc=3, output_nc=3, ngf=64, n_blocks=6, img_size=128).to(self.device)
        ckpt = torch.load(ugatit_weights, map_location=self.device)
        self.ugatit.load_state_dict(ckpt["genA2B"] if "genA2B" in ckpt else ckpt)
        self.ugatit.eval()

        # Мел-преобразование строго под параметры обучения Wav2Lip128 (16 кГц)
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=800, win_length=800, hop_length=200,
            n_mels=80, f_min=55.0, f_max=7600.0
        ).to(self.device)

    def create_avatar_video(self, photo_path: str, text: str, output_mp4: str = "final_avatar.mp4") -> str:
        """
        Полный цикл: Текст -> Аудио -> Анимация губ -> Аниме-стилизация -> MP4.
        """
        if not os.path.exists(photo_path):
            raise FileNotFoundError(f"Изображение не найдено: {photo_path}")

        # Шаг 1: Синтез речи
        temp_wav = "temp_speech.wav"
        _, waveform_16k = self.tts.synthesize(text=text, output_wav_path=temp_wav)

        # Убираем фоновый гул Griffin-Lim и усиливаем пики речи для чёткой работы Wav2Lip128
        # waveform_16k = waveform_16k / (torch.max(torch.abs(waveform_16k)) + 1e-6)  # Нормализация в [-1, 1]
        # Всё, что тише 15% от пика — обнуляем (делаем настоящую тишину в паузах)
        # waveform_16k = torch.where(torch.abs(waveform_16k) < 0.15, torch.zeros_like(waveform_16k), waveform_16k)
        # Нелинейно усиливаем громкие гласные (компрессия/экспандер)
        # waveform_16k = torch.sign(waveform_16k) * (torch.abs(waveform_16k) ** 0.7)

        # Шаг 2: Подготовка фото [1, 6, 128, 128]
        img_bgr = cv2.imread(photo_path)
        if img_bgr is None:
            raise ValueError("Не удалось прочитать изображение.")
        img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (128, 128)), cv2.COLOR_BGR2RGB)
        ref_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().unsqueeze(0).to(self.device) / 255.0

        masked_tensor = ref_tensor.clone()
        masked_tensor[:, :, 64:, :] = 0.0
        face_input = torch.cat([masked_tensor, ref_tensor], dim=1)

        # Шаг 3: Покадровая генерация (Wav2Lip128 -> U-GAT-IT)
        mel = torch.log(torch.clamp(self.mel_transform(waveform_16k), min=1e-5))
        num_frames = max(1, int(mel.shape[2] / 3.2))

        temp_video = "temp_video.mp4"
        writer = cv2.VideoWriter(temp_video, cv2.VideoWriter_fourcc(*"mp4v"), 25, (128, 128))

        with torch.no_grad():
            for frame_idx in range(num_frames):
                mel_center = int(frame_idx * 3.2)
                start_step = max(0, mel_center - 8)
                mel_crop = mel[:, :, start_step:start_step + 16]
                if mel_crop.shape[2] < 16:
                    mel_crop = torch.nn.functional.pad(mel_crop, (0, 16 - mel_crop.shape[2]))

                talking_face = self.lipsync(mel_crop.unsqueeze(0), face_input)
                ugatit_out = self.ugatit(talking_face * 2.0 - 1.0)
                if isinstance(ugatit_out, tuple):
                    ugatit_out = ugatit_out[0]

                anime_frame = ((ugatit_out.squeeze(0).permute(1, 2, 0).cpu().numpy() + 1.0) / 2.0 * 255.0)
                writer.write(cv2.cvtColor(anime_frame.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

        writer.release()

        # Шаг 4: Финальная сборка MP4 со звуком (MP3/44.1кГц для совместимости с Windows)
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([
            ffmpeg_exe, "-y", "-i", temp_video, "-i", temp_wav,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-af", "dynaudnorm", "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-shortest", output_mp4
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        os.remove(temp_video)
        os.remove(temp_wav)
        return output_mp4

if __name__ == "__main__":
    main_dir = "D:\Programming\PyCharm 2025.1.1.1\PROJECTS\DigitalAvatarGenerator\checkpoints"
    digital_avatar_pipeline = DigitalAvatarPipeline(
        os.path.join(main_dir, "tacotron2_ruslan_best.pth"),
        os.path.join(main_dir, "wav2lip_128_best.pth"),
        os.path.join(main_dir, "checkpoint_epoch_45.pth"),
    )
    digital_avatar_pipeline.create_avatar_video(
        os.path.join(main_dir, "aw.png"),
        "Доброе утро, голос у аватар всё ещё как у робота из преисподнии, но... Чуть лучше",
    )