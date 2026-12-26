import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
from lipsync.data.dataset import GridLipSyncDataset
# Импортируй Wav2Lip128 из файла с архитектурой, который мы написали выше
from lipsync.train.model import Wav2Lip128
import tqdm

from lipsync.train_coeffs import *


def weighted_l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Усиленный штраф за ошибку в нижней половине лица (область губ)."""
    upper_loss = nn.functional.l1_loss(pred[:, :, :64, :], target[:, :, :64, :])
    lower_loss = nn.functional.l1_loss(pred[:, :, 64:, :], target[:, :, 64:, :])
    return 0.2 * upper_loss + 0.8 * lower_loss

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = GridLipSyncDataset(r"D:\Programming\Datasets\DigitalAvatars\GRID corpus lipsync preprocessed")

    # Делим на train (90%) и val (10%)
    val_size = max(1, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    model = Wav2Lip128().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    epochs = 50
    train_losses, val_losses = [], []
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        running_train = 0.0
        for mel, face_in, target in tqdm.tqdm(train_loader):
            mel, face_in, target = mel.to(device), face_in.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(mel, face_in)
            loss = weighted_l1_loss(output, target)
            loss.backward()
            optimizer.step()

            running_train += loss.item()

        avg_train = running_train / len(train_loader)
        train_losses.append(avg_train)

        # Валидация
        model.eval()
        running_val = 0.0
        with torch.no_grad():
            for mel, face_in, target in val_loader:
                mel, face_in, target = mel.to(device), face_in.to(device), target.to(device)
                output = model(mel, face_in)
                running_val += weighted_l1_loss(output, target).item()

        avg_val = running_val / len(val_loader)
        val_losses.append(avg_val)

        print(f"Epoch [{epoch}/{epochs}] | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), os.path.join(checkpoints_dir, "wav2lip_128_best.pth"))

    # Сохраняем график обучения для отчёта (Критерий Б4)
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted L1 Loss")
    plt.title("Wav2Lip128 Training Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig("lipsync_loss_curve.png")
    print("Обучение завершено. Веса и график сохранены.")

if __name__ == "__main__":
    train()
