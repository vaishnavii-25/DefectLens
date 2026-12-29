from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from defectlens.dataset import BottleDataset
from defectlens.model import CNNAutoencoder


def train_model():
    # Configuration
    batch_size = 16
    epochs = 50
    learning_rate = 0.001
    validation_ratio = 0.2

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # Load only normal training images
    dataset = BottleDataset(
        root_dir="data/processed/bottle",
        split="train"
    )

    # Split into training and validation sets
    val_size = int(len(dataset) * validation_ratio)
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # Initialise model, loss and optimiser
    model = CNNAutoencoder().to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_val_loss = float("inf")

    checkpoint_dir = Path("artifacts/cnn_autoencoder")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Training loop
    for epoch in range(epochs):

        model.train()
        train_loss = 0.0

        for batch in train_loader:
            images = batch["image"].to(device)

            optimizer.zero_grad()

            reconstructed = model(images)
            loss = criterion(reconstructed, images)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation loop
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)

                reconstructed = model(images)
                loss = criterion(reconstructed, images)

                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.6f} "
            f"Validation Loss: {val_loss:.6f}"
        )

        # Save the best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss
                },
                checkpoint_dir / "best_model.pth"
            )

            print("Best model checkpoint saved!")

    print("Training complete!")
    print(f"Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    train_model()
