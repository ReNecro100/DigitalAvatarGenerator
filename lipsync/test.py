import os
import subprocess
import cv2
import numpy as np
import torch
import torchaudio
import scipy.io.wavfile as wavfile
import imageio_ffmpeg

from lipsync.train.model import Wav2Lip128
# ЗАМЕНИ НА СВОЙ ИМПОРТ ГЕНЕРАТОРА U-GAT-IT:
from train.models.generator import ResnetGenerator

def run_cascade_test(
    face_image_path: str,
    audio_wav_path: str,
    wav2lip_weights: str,
    ugatit_weights: str,
    output_mp4_path: str = "cascade_anime_avatar.mp4",
    fps: int = 25,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Загружаем Wav2Lip128
    lipsync_model = Wav2Lip128().to(device)
    lipsync_model.load_state_dict(torch.load(wav2lip_weights, map_location=device))
    lipsync_model.eval()

    # 2. Загружаем генератор U-GAT-IT (проверь аргументы под свой класс!)
    # Стандартные параметры: input_nc=3, output_nc=3, ngf=64, n_blocks=4, img_size=128
    ugatit_gen = ResnetGenerator(input_nc=3, output_nc=3, ngf=64, n_blocks=6, img_size=128).to(device)
    checkpoint = torch.load(ugatit_weights, map_location=device)
    # Если сохранял словарь чекпоинта, веса лежат под ключом 'genA2B'
    state_dict = checkpoint["genA2B"] if "genA2B" in checkpoint else checkpoint
    ugatit_gen.load_state_dict(state_dict)
    ugatit_gen.eval()

    # 3. Подготовка исходного фото [1, 6, 128, 128]
    img_bgr = cv2.imread(face_image_path)
    img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (128, 128)), cv2.COLOR_BGR2RGB)
    ref_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0

    masked_tensor = ref_tensor.clone()
    masked_tensor[:, :, 64:, :] = 0.0
    face_input = torch.cat([masked_tensor, ref_tensor], dim=1)

    # 4. Подготовка мел-спектрограммы из аудио
    sr, audio_np = wavfile.read(audio_wav_path)
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1)
    waveform = torch.from_numpy(audio_np).float().unsqueeze(0) / 32768.0
    if sr != 16000:
        waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=800, win_length=800, hop_length=200,
        n_mels=80, f_min=55.0, f_max=7600.0
    )
    mel = torch.log(torch.clamp(mel_transform(waveform), min=1e-5)).to(device)

    num_frames = int(mel.shape[2] / 3.2)
    temp_video = "temp_anime_silent.mp4"
    writer = cv2.VideoWriter(temp_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (128, 128))

    # 5. Покадровый прогон: Wav2Lip [0, 1] -> нормализация [-1, 1] -> U-GAT-IT -> кадр
    with torch.no_grad():
        for frame_idx in range(num_frames):
            mel_center = int(frame_idx * 3.2)
            start_step = max(0, mel_center - 8)
            mel_crop = mel[:, :, start_step:start_step + 16]
            if mel_crop.shape[2] < 16:
                mel_crop = torch.nn.functional.pad(mel_crop, (0, 16 - mel_crop.shape[2]))

            # Шаг А: Генерация кадра с движением губ в диапазоне [0, 1]
            talking_face = lipsync_model(mel_crop.unsqueeze(0), face_input)  # [1, 3, 128, 128]

            # Шаг Б: Перевод из [0, 1] в [-1, 1] для входа U-GAT-IT
            ugatit_in = talking_face * 2.0 - 1.0

            # Шаг В: Генерация аниме-кадра (в U-GAT-IT forward часто возвращает кортеж (fake, cam_logit, heatmap))
            ugatit_out = ugatit_gen(ugatit_in)
            if isinstance(ugatit_out, tuple):
                ugatit_out = ugatit_out[0]

            # Возврат из [-1, 1] в [0, 255]
            anime_frame = ((ugatit_out.squeeze(0).permute(1, 2, 0).cpu().numpy() + 1.0) / 2.0 * 255.0)
            anime_frame = anime_frame.clip(0, 255).astype(np.uint8)
            writer.write(cv2.cvtColor(anime_frame, cv2.COLOR_RGB2BGR))

    writer.release()

    # 6. Склейка со звуком (используем libmp3lame, чтобы точно играло на Windows)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-i", temp_video,
        "-i", audio_wav_path,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-af", "dynaudnorm",
        "-c:a", "libmp3lame",
        "-b:a", "192k",
        "-ar", "44100",
        "-ac", "2",
        "-shortest",
        output_mp4_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    os.remove(temp_video)
    print(f"Готово: {output_mp4_path}")

if __name__ == "__main__":
    run_cascade_test(
        face_image_path = r"D:\Programming\PyCharm 2025.1.1.1\PROJECTS\DigitalAvatarGenerator\checkpoints\aw.png",
        audio_wav_path = r"D:\Programming\Datasets\DigitalAvatars\GRID corpus lipsync preprocessed\s1_bbaf2n\audio.wav",
        wav2lip_weights = r"D:\Programming\PyCharm 2025.1.1.1\PROJECTS\DigitalAvatarGenerator\checkpoints\wav2lip_128_best.pth",
        ugatit_weights = r"D:\Programming\PyCharm 2025.1.1.1\PROJECTS\DigitalAvatarGenerator\checkpoints\checkpoint_epoch_45.pth",
        output_mp4_path = r"D:\Programming\PyCharm 2025.1.1.1\PROJECTS\DigitalAvatarGenerator\checkpoints\cascade_anime_avatar.mp4",
        fps = 25,
    )