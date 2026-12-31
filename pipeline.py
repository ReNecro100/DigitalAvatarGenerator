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
from photo2anime.train.models.generator import ResnetGenerator

class DigitalAvatarPipeline:
    """Сквозной пайплайн генерации говорящего аниме-аватара из фото и текста."""

    def __init__(self, tts_weights: str, lipsync_weights: str, ugatit_weights: str):
        """
        Создание параметров и моделей класса
        :param tts_weights: путь весов для модуля TTS (архитектура Tacotron2)
        :param lipsync_weights: путь весов для модуля lipsync (архитектура Wav2Lip)
        :param ugatit_weights: путь весов для модуля photo2anime (архитектура U-GAT-IT)
        """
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

    def synthesize(self, text: str):
        """
            Синтез речи
            :param text: текст, который нужно озвучить
            :return: аудио-файл в формате .wav с озвученным текстом
            """
        temp_wav = "temp_speech.wav"
        _, waveform_16k = self.tts.synthesize(text=text, output_wav_path=temp_wav)

        with open(temp_wav, "rb") as f:
            audio_bytes = f.read()

        if os.path.exists(temp_wav):
            os.remove(temp_wav)

        # Убираем фоновый гул Griffin-Lim и усиливаем пики речи для чёткой работы Wav2Lip128
        waveform_16k = waveform_16k / (torch.max(torch.abs(waveform_16k)) + 1e-6)  # Нормализация в [-1, 1]
        # Всё, что тише 15% от пика — обнуляем (делаем настоящую тишину в паузах)
        waveform_16k = torch.where(torch.abs(waveform_16k) < 0.15, torch.zeros_like(waveform_16k), waveform_16k)
        # Нелинейно усиливаем громкие гласные (компрессия/экспандер)
        # waveform_16k = torch.sign(waveform_16k) * (torch.abs(waveform_16k) ** 0.7)

        return {
            "waveform": waveform_16k,
            "audio": audio_bytes
        }

    def photo_prep(self, photo_path: str):
        """
        Подготовка фото к генерации видео (поиск лица, уменьшение)
        :param photo_path: путь к фото
        :return: байты обработанного фото
        """
        img_bgr = cv2.imread(photo_path)
        if img_bgr is None:
            raise ValueError("Не удалось прочитать изображение.")

        # Локализация лица встроенным детектором OpenCV
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

        if len(faces) > 0:
            # Берём самое крупное найденное лицо и добавляем отступ 30% для причёски и шеи
            x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
            pad_w, pad_h = int(w * 0.15), int(h * 0.15)
            img_h, img_w, _ = img_bgr.shape

            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(img_w, x + w + pad_w)
            y2 = min(img_h, y + h + pad_h)
            img_bgr = img_bgr[y1:y2, x1:x2]

        img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (128, 128)), cv2.COLOR_BGR2RGB)
        ref_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().unsqueeze(0).to(self.device) / 255.0

        masked_tensor = ref_tensor.clone()
        masked_tensor[:, :, 64:, :] = 0.0
        face_input = torch.cat([masked_tensor, ref_tensor], dim=1)

        return face_input
    def create_avatar_video(self, photo_path: str, text: str) -> bytes:
        """
    Создание цифрового аватара (анимешная версия человека что-то говорит)
    :param photo: фото пользователя, на основе которого будет создаваться аватар
    :param text: текст, который прочитает аватар
    :return: видео, где анимешная версия человека что-то говорит
    """

        # Шаг 1: Синтез речи
        synthesized_speech = self.synthesize(text)
        temp_wav = "temp_speech.wav"
        with open(temp_wav, "wb") as f:
            f.write(synthesized_speech['audio'])

        # Шаг 2: Подготовка фото [1, 6, 128, 128]
        face_input = self.photo_prep(photo_path)

        # Шаг 3: Покадровая генерация (Wav2Lip128 -> U-GAT-IT)
        mel = torch.log(torch.clamp(self.mel_transform(synthesized_speech['waveform']), min=1e-5))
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
        output_mp4 = "temp_output_video.mp4"

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([
            ffmpeg_exe, "-y", "-i", temp_video, "-i", temp_wav,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-af", "dynaudnorm", "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-shortest", output_mp4
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        with open(output_mp4, "rb") as f:
            video_bytes = f.read()

        for path in (temp_video, temp_wav, output_mp4):
            if os.path.exists(path):
                os.remove(path)

        return video_bytes