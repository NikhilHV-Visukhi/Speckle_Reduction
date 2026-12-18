# train.py
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from model import UNet_N2V
from dataset import UltrasoundN2VDataset

# Very important on Windows - protect everything
if __name__ == '__main__':
    # Prevent recursive spawning (Windows safety)
    # This line is sometimes needed even with if __name__
    torch.multiprocessing.set_start_method('spawn', force=True)

    print("Script started - main process")
    print(f"Current working directory: {os.getcwd()}")
    print(f"Python executable: {sys.executable}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Use absolute path to avoid any relative path confusion
    train_dir = os.path.abspath("data/train")
    print(f"Looking for training images in: {train_dir}")

    if not os.path.isdir(train_dir):
        print(f"ERROR: Folder does not exist → {train_dir}")
        print("Please create 'data/train' folder and put your .png / .jpg images there.")
        sys.exit(1)

    dataset = UltrasoundN2VDataset(
        root_dir=train_dir,
        patch_size=64,
        blindspot_size=7
    )

    print(f"Dataset initialized - found {len(dataset.paths)} images")

    # Use num_workers=0 on Windows (safest)
    # Only change to 2-4 AFTER everything else works
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,           # ← this line fixes most Windows issues
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False
    )

    print(f"DataLoader created with {len(loader)} batches per epoch")

    model = UNet_N2V(in_channels=7).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    criterion = nn.MSELoss(reduction='none')

    epochs = 100

    for epoch in range(epochs):
        total_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")

        for batch_idx, (features, mask) in enumerate(pbar):
            features = features.to(device)
            mask = mask.to(device)

            optimizer.zero_grad()
            pred = model(features)

            masked_loss = criterion(pred, features[:, 0:1, :, :]) * mask
            loss = masked_loss.sum() / (mask.sum() + 1e-8)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({'batch_loss': f"{loss.item():.4f}"})

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch+1:3d} | Avg Loss: {avg_loss:.6f}")

    torch.save(model.state_dict(), "atss_n2v_model.pth")
    print("Training finished. Model saved as atss_n2v_model.pth")