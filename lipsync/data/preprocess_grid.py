import os
import glob
import subprocess
import cv2
import imageio_ffmpeg

def preprocess_grid(raw_videos_dir: str, output_dir: str, img_size: int = 128):
    os.makedirs(output_dir, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    video_paths = glob.glob(os.path.join(raw_videos_dir, "**", "*.mpg"), recursive=True) + \
                  glob.glob(os.path.join(raw_videos_dir, "**", "*.mp4"), recursive=True)

    print(f"Найдено видеофайлов: {len(video_paths)}")

    for idx, v_path in enumerate(video_paths):
        clip_name = f"{os.path.basename(os.path.dirname(v_path))}_{os.path.splitext(os.path.basename(v_path))[0]}"
        clip_dir = os.path.join(output_dir, clip_name)
        os.makedirs(clip_dir, exist_ok=True)

        wav_path = os.path.join(clip_dir, "audio.wav")

        # 1. Извлечение моно-аудио 16 кГц напрямую через ffmpeg (без torchcodec)
        cmd = [
            ffmpeg_exe, "-y", "-i", v_path,
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            wav_path
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        # 2. Извлечение кадров
        cap = cv2.VideoCapture(v_path)
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            h, w, _ = frame.shape
            crop_size = min(h, w)
            start_x = (w - crop_size) // 2
            start_y = max(0, (h - crop_size) // 2 - int(h * 0.05))
            cropped = frame[start_y:start_y + crop_size, start_x:start_x + crop_size]
            resized = cv2.resize(cropped, (img_size, img_size), interpolation=cv2.INTER_AREA)

            cv2.imwrite(os.path.join(clip_dir, f"{frame_idx:03d}.jpg"), resized)
            frame_idx += 1
        cap.release()

        if (idx + 1) % 100 == 0:
            print(f"Обработано {idx + 1}/{len(video_paths)} клипов")

if __name__ == "__main__":
    preprocess_grid("D:\Programming\Datasets\DigitalAvatars\GRID corpus lipsync", "D:\Programming\Datasets\DigitalAvatars\GRID corpus lipsync preprocessed")