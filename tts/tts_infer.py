import torch
import torchaudio
import scipy.io.wavfile as wavfile
from tts.data.dataset import SYMBOLS, text_to_sequence

class AvatarTTS:
    """Генератор речи на базе обученного Tacotron 2 и вокодера Griffin-Lim."""

    def __init__(self, weights_path: str = "tacotron2_ruslan_best.pth", device: str = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tts_sr = 22050
        self.lipsync_sr = 16000

        # Загружаем Tacotron 2
        self.model = torchaudio.models.Tacotron2(
            n_mels=80, n_symbol=len(SYMBOLS), decoder_max_step=1000
        ).to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()

        # Вокодер Griffin-Lim (параметры строго совпадают с tts_dataset.py)
        self.inv_mel = torchaudio.transforms.InverseMelScale(
            n_stft=1024 // 2 + 1, n_mels=80, sample_rate=self.tts_sr,
            f_min=0.0, f_max=8000.0, norm="slaney", mel_scale="slaney"
        ).to(self.device)
        self.griffin_lim = torchaudio.transforms.GriffinLim(
            n_fft=1024, win_length=1024, hop_length=256, n_iter=60, momentum=0.99
        ).to(self.device)

        self.resampler = torchaudio.transforms.Resample(self.tts_sr, self.lipsync_sr).to(self.device)

    def synthesize(self, text: str, output_wav_path: str = "tts_output.wav") -> tuple[str, torch.Tensor]:
        """
        Генерирует WAV-файл (22050 Гц) и возвращает тензор аудио (16000 Гц) для Wav2Lip.
        """
        if not text or not text.strip():
            raise ValueError("Входной текст для синтеза речи не может быть пустым.")

        seq = text_to_sequence(text).unsqueeze(0).to(self.device)  # [1, Text_Len]
        lengths = torch.tensor([seq.shape[1]], dtype=torch.long, device=self.device)

        with torch.no_grad():
            # infer() сам генерирует кадры до срабатывания стоп-токена
            mel_postnet, _, _ = self.model.infer(seq, lengths)  # [1, 80, Mel_Len]

            # Восстанавливаем линейную амплитуду и звуковую волну
            linear_spec = self.inv_mel(torch.exp(mel_postnet))
            waveform_22k = self.griffin_lim(linear_spec)  # [1, T]

            # Сохраняем WAV через scipy (без torchcodec)
            audio_np = (waveform_22k.squeeze(0).cpu().numpy() * 32767.0).clip(-32768, 32767).astype("int16")
            wavfile.write(output_wav_path, self.tts_sr, audio_np)

            # Готовим 16 кГц для подачи в Wav2Lip128
            waveform_16k = self.resampler(waveform_22k)

        return output_wav_path, waveform_16k
