import torch

from defectlens.model import CNNAutoencoder


def test_model():
    model = CNNAutoencoder()

    # Simulate a batch of 16 RGB images
    sample = torch.rand(16, 3, 256, 256)

    reconstructed = model(sample)

    print("Input shape:", sample.shape)
    print("Output shape:", reconstructed.shape)
    print("Output minimum:", reconstructed.min().item())
    print("Output maximum:", reconstructed.max().item())

    assert reconstructed.shape == sample.shape
    assert reconstructed.min() >= 0
    assert reconstructed.max() <= 1

    print("All model checks passed!")


if __name__ == "__main__":
    test_model()
