import torch
import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    """
    Fixed generator architecture:
    100 -> 256 -> 512 -> 1024 -> 28*28
    LeakyReLU internals; Sigmoid output in [0,1].
    """
    def __init__(self, g_output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(100, 256)
        self.fc2 = nn.Linear(256, 512)
        self.fc3 = nn.Linear(512, 1024)
        self.fc4 = nn.Linear(1024, g_output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.leaky_relu(self.fc1(x), 0.2, inplace=True)
        x = F.leaky_relu(self.fc2(x), 0.2, inplace=True)
        x = F.leaky_relu(self.fc3(x), 0.2, inplace=True)
        return torch.sigmoid(self.fc4(x))


def sn(module: nn.Module) -> nn.Module:
    """Apply spectral norm to all Linear layers of a module (in-place) and return it."""
    for name, layer in module.named_modules():
        if isinstance(layer, nn.Linear):
            nn.utils.spectral_norm(layer)
    return module


class Discriminator(nn.Module):
    """
    Discriminator with spectral normalization and dropout regularization.
    Outputs logits (no sigmoid); use BCEWithLogitsLoss.
    """
    def __init__(self, d_input_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(d_input_dim, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, 1)
        self.drop1 = nn.Dropout(p=0.3)
        self.drop2 = nn.Dropout(p=0.3)
        self.drop3 = nn.Dropout(p=0.3)

        # Apply spectral norm to linear layers
        sn(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.leaky_relu(self.fc1(x), 0.2, inplace=True)
        x = self.drop1(x)
        x = F.leaky_relu(self.fc2(x), 0.2, inplace=True)
        x = self.drop2(x)
        x = F.leaky_relu(self.fc3(x), 0.2, inplace=True)
        x = self.drop3(x)
        return self.fc4(x)  # logits
