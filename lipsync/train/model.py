import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv2dBlock(nn.Module):
    """Базовый свёрточный блок: Conv2d -> BatchNorm -> ReLU (опционально с residual-связью)."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, residual: bool = False):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.act = nn.ReLU(inplace=True)
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.residual:
            out = out + x
        return self.act(out)

class Conv2dTransposeBlock(nn.Module):
    """Блок апсемплинга для декодера: ConvTranspose2d -> BatchNorm -> ReLU."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 2, padding: int = 1, output_padding: int = 1):
        super().__init__()
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.deconv(x)

class Wav2Lip128(nn.Module):
    """
    Архитектура Wav2Lip, адаптированная под разрешение 128x128.
    Вход:
      - audio_sequences: мел-спектрограмма [B, 1, 80, 16]
      - face_sequences: конкатенация [masked_face, ref_face] -> [B, 6, 128, 128]
    Выход:
      - сгенерированный кадр лица [B, 3, 128, 128] в диапазоне [0, 1]
    """
    def __init__(self):
        super().__init__()

        # 1. Энкодер лица (сжимает 128x128 -> 1x1)
        self.face_encoder_blocks = nn.ModuleList([
            nn.Sequential(Conv2dBlock(6, 16, kernel_size=7, stride=1, padding=3)),           # 0: 128x128
            nn.Sequential(
                Conv2dBlock(16, 32, kernel_size=3, stride=2, padding=1),                     # 1: 64x64
                Conv2dBlock(32, 32, kernel_size=3, stride=1, padding=1, residual=True)
            ),
            nn.Sequential(
                Conv2dBlock(32, 64, kernel_size=3, stride=2, padding=1),                     # 2: 32x32
                Conv2dBlock(64, 64, kernel_size=3, stride=1, padding=1, residual=True)
            ),
            nn.Sequential(
                Conv2dBlock(64, 128, kernel_size=3, stride=2, padding=1),                    # 3: 16x16
                Conv2dBlock(128, 128, kernel_size=3, stride=1, padding=1, residual=True)
            ),
            nn.Sequential(
                Conv2dBlock(128, 256, kernel_size=3, stride=2, padding=1),                   # 4: 8x8
                Conv2dBlock(256, 256, kernel_size=3, stride=1, padding=1, residual=True)
            ),
            nn.Sequential(
                Conv2dBlock(256, 512, kernel_size=3, stride=2, padding=1),                   # 5: 4x4
                Conv2dBlock(512, 512, kernel_size=3, stride=1, padding=1, residual=True)
            ),
            nn.Sequential(
                Conv2dBlock(512, 512, kernel_size=4, stride=1, padding=0)                    # 6: 1x1
            )
        ])

        # 2. Энкодер аудио (сжимает 80x16 -> 1x1)
        self.audio_encoder = nn.Sequential(
            Conv2dBlock(1, 32, kernel_size=3, stride=1, padding=1),
            Conv2dBlock(32, 32, kernel_size=3, stride=1, padding=1, residual=True),

            Conv2dBlock(32, 64, kernel_size=3, stride=(3, 1), padding=1),                    # 27x16
            Conv2dBlock(64, 64, kernel_size=3, stride=1, padding=1, residual=True),

            Conv2dBlock(64, 128, kernel_size=3, stride=3, padding=1),                        # 9x6
            Conv2dBlock(128, 128, kernel_size=3, stride=1, padding=1, residual=True),

            Conv2dBlock(128, 256, kernel_size=3, stride=(3, 2), padding=1),                  # 3x3
            Conv2dBlock(256, 256, kernel_size=3, stride=1, padding=1, residual=True),

            Conv2dBlock(256, 512, kernel_size=3, stride=1, padding=0),                       # 1x1
            Conv2dBlock(512, 512, kernel_size=1, stride=1, padding=0)                        # 1x1
        )

        # 3. Декодер лица (восстанавливает 1x1 -> 128x128 со skip-connections)
        self.face_decoder_blocks = nn.ModuleList([
            nn.Sequential(Conv2dBlock(512, 512, kernel_size=1, stride=1, padding=0)),                                     # 1x1
            nn.Sequential(Conv2dTransposeBlock(1024, 512, kernel_size=4, stride=1, padding=0, output_padding=0)),         # 4x4 (512 + 512 skip)
            nn.Sequential(Conv2dTransposeBlock(1024, 256, kernel_size=3, stride=2, padding=1, output_padding=1)),         # 8x8 (512 + 512 skip)
            nn.Sequential(Conv2dTransposeBlock(512, 128, kernel_size=3, stride=2, padding=1, output_padding=1)),          # 16x16 (256 + 256 skip)
            nn.Sequential(Conv2dTransposeBlock(256, 64, kernel_size=3, stride=2, padding=1, output_padding=1)),           # 32x32 (128 + 128 skip)
            nn.Sequential(Conv2dTransposeBlock(128, 32, kernel_size=3, stride=2, padding=1, output_padding=1)),           # 64x64 (64 + 64 skip)
            nn.Sequential(Conv2dTransposeBlock(64, 16, kernel_size=3, stride=2, padding=1, output_padding=1))             # 128x128 (32 + 32 skip)
        ])

        # Финальная проекция в RGB
        self.output_block = nn.Sequential(
            Conv2dBlock(32, 16, kernel_size=3, stride=1, padding=1), # 16 + 16 skip
            nn.Conv2d(16, 3, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, audio_sequences: torch.Tensor, face_sequences: torch.Tensor) -> torch.Tensor:
        # Кодируем аудио
        audio_embedding = self.audio_encoder(audio_sequences)  # [B, 512, 1, 1]

        # Кодируем лицо с сохранением промежуточных карт признаков (skip-connections)
        feats = []
        x = face_sequences
        for f_block in self.face_encoder_blocks:
            x = f_block(x)
            feats.append(x)

        # Начинаем декодирование с аудио-эмбеддинга
        x = audio_embedding
        for d_block in self.face_decoder_blocks:
            x = d_block(x)
            # Достаём соответствующий тензор из энкодера с конца списка и склеиваем по каналам
            skip = feats.pop()
            x = torch.cat((x, skip), dim=1)

        return self.output_block(x)
