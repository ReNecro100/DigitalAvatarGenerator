import os
import torch
import torch.nn as nn
import tqdm
from torch.utils.data import DataLoader, random_split
import torchaudio
import matplotlib.pyplot as plt

import tts.train.train_coeffs as train_coeffs
from tts.data.dataset import RuslanTTSDataset, tacotron2_collate_fn, SYMBOLS

class Tacotron2Loss(nn.Module):
    """Функция потерь: MSE для двух спектрограмм (до/после PostNet) + BCE для стоп-токена."""
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss(reduction="none")
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, mel_out, mel_postnet, gate_out, mel_target, gate_target, mel_lengths):
        # Создаём маску [B, Max_Mel_Len], где True — реальный звук, False — нулевой паддинг
        max_len = mel_target.shape[2]
        ids = torch.arange(0, max_len, device=mel_target.device).unsqueeze(0)
        mask = (ids < mel_lengths.unsqueeze(1)).float()  # [B, Max_Mel_Len]

        mel_mask = mask.unsqueeze(1)  # [B, 1, Max_Mel_Len]

        # Считаем MSE только по реальной длине аудио
        loss_mel1 = (self.mse(mel_out, mel_target) * mel_mask).sum() / (mel_mask.sum() * 80.0)
        loss_mel2 = (self.mse(mel_postnet, mel_target) * mel_mask).sum() / (mel_mask.sum() * 80.0)
        loss_gate = (self.bce(gate_out, gate_target) * mask).sum() / mask.sum()

        return loss_mel1 + loss_mel2 + loss_gate

def train_tts():
    DATA_DIR = r"D:\Programming\Datasets\DigitalAvatars\RUSLAN"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = RuslanTTSDataset(DATA_DIR)
    val_size = max(1, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds, batch_size=train_coeffs.BATCH_SIZE, shuffle=True, collate_fn=tacotron2_collate_fn, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_coeffs.BATCH_SIZE, shuffle=False, collate_fn=tacotron2_collate_fn, num_workers=2, pin_memory=True
    )

    # Инициализация эталонного Tacotron 2 с нуля под размер нашего словаря SYMBOLS
    model = torchaudio.models.Tacotron2(
        n_mels=80,
        n_symbol=len(SYMBOLS),
        decoder_max_step=1000
    ).to(device)

    model.load_state_dict(torch.load(os.path.join(train_coeffs.CHECKPOINT_DIR, "tacotron2_ruslan_best.pth")))

    criterion = Tacotron2Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-6)
    scaler = torch.amp.GradScaler("cuda")  # Смешанная точность FP16 для ускорения на RTX 5060

    epochs = train_coeffs.EPOCHS
    train_losses, val_losses = [], []
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        running_train = 0.0

        for text_pad, text_len, mel_pad, mel_len, gate_pad in tqdm.tqdm(train_loader):
            text_pad, text_len = text_pad.to(device), text_len.to(device)
            mel_pad, mel_len = mel_pad.to(device), mel_len.to(device)
            gate_pad = gate_pad.to(device)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda"):
                mel_out, mel_postnet, gate_out, _ = model(text_pad, text_len, mel_pad, mel_len)
                loss = criterion(mel_out, mel_postnet, gate_out, mel_pad, gate_pad, mel_len)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_train += loss.item()

        avg_train = running_train / len(train_loader)
        train_losses.append(avg_train)

        # Валидация
        model.eval()
        running_val = 0.0
        with torch.no_grad():
            for text_pad, text_len, mel_pad, mel_len, gate_pad in val_loader:
                text_pad, text_len = text_pad.to(device), text_len.to(device)
                mel_pad, mel_len = mel_pad.to(device), mel_len.to(device)
                gate_pad = gate_pad.to(device)

                with torch.amp.autocast("cuda"):
                    mel_out, mel_postnet, gate_out, _ = model(text_pad, text_len, mel_pad, mel_len)
                    loss = criterion(mel_out, mel_postnet, gate_out, mel_pad, gate_pad, mel_len)

                running_val += loss.item()

        avg_val = running_val / len(val_loader)
        val_losses.append(avg_val)

        print(f"Epoch [{epoch}/{epochs}] | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), os.path.join(train_coeffs.CHECKPOINT_DIR, "tacotron2_ruslan_best.pth"))

    # График обучения для отчёта (Критерий Б4)
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Tacotron2 Loss")
    plt.title("Tacotron 2 Training Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig("tts_loss_curve.png")
    print("Обучение TTS завершено.")

if __name__ == "__main__":
    train_tts()
