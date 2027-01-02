import os
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from pipeline import DigitalAvatarPipeline

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints")

creator = DigitalAvatarPipeline(
        os.path.join(CHECKPOINTS_DIR, "tacotron2_ruslan_best.pth"),
        os.path.join(CHECKPOINTS_DIR, "wav2lip_128_best.pth"),
        os.path.join(CHECKPOINTS_DIR, "checkpoint_epoch_45.pth"),
    )

@app.post("/text_to_speech")
def text_to_speech(text: str = Form(...)):
    """
    Синтез речи через встроенный TTS-модуль
    :param text: текст, который нужно озвучить
    :return: аудио-файл в формате .wav с озвученным текстом
    """
    if text is None or not text or not text.strip():
        raise HTTPException(status_code=400, detail="Пользователь не прислал текст для озвучки")
    try:
        audio = creator.synthesize(text)["audio"]
        return Response(
            content=audio,
            media_type="audio/wav",
            headers={"Content-Disposition": 'attachment; filename="speech.wav"'}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка сервера: {e}")


@app.post("/create_avatar")
def create_avatar(photo: UploadFile = File(...), text: str = Form(...)):
    """
    Создание цифрового аватара (анимешная версия человека что-то говорит)
    :param photo: фото пользователя, на основе которого будет создаваться аватар
    :param text: текст, который прочитает аватар
    :return: видео, где анимешная версия человека что-то говорит
    """
    if text is None or not text or not text.strip():
        raise HTTPException(status_code=400, detail="Пользователь не прислал текст для озвучки")
    if photo.filename is None or photo.filename == "":
        raise HTTPException(status_code=400, detail="Пользователь не прислал файл")
    if not photo.filename.lower().endswith((".png", ".jpg", ".jpeg")):
        raise HTTPException(status_code=400, detail="Поддерживаются только PNG и JPG")
    try:
        with open(photo.filename, "wb") as f:
            f.write(photo.file.read())
        video_object = creator.create_avatar_video(photo.filename, text)
        return Response(
            content=video_object,
            media_type="video/mp4",
            headers={"Content-Disposition": 'attachment; filename="avatar.mp4"'}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка сервера: {e}")
    finally:
        if os.path.exists(photo.filename):
            os.remove(photo.filename)