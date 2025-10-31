import os
from typing import Tuple

import torch
import torch.nn.functional as F


def _add_instance_noise(x: torch.Tensor, std: float = 0.05) -> torch.Tensor:
    """Add small Gaussian noise to inputs for discriminator stability."""
    if std <= 0.0:
        return x
    noise = torch.randn_like(x) * std
    return torch.clamp(x + noise, 0.0, 1.0)


def D_train(x: torch.Tensor,
            G: torch.nn.Module,
            D: torch.nn.Module,
            D_optimizer: torch.optim.Optimizer,
            device: torch.device,
            label_smooth: float = 0.9,
            inst_noise_std: float = 0.05) -> Tuple[float, float]:
    """
    Train discriminator one step with non-saturating loss and logits.
    Returns (loss, real_score_mean).
    """
    D.zero_grad()

    # Real batch
    x_real = x.to(device)
    x_real = _add_instance_noise(x_real, inst_noise_std)
    y_real = torch.full((x_real.size(0), 1), fill_value=label_smooth, device=device)
    D_real_logits = D(x_real)
    D_real_loss = F.binary_cross_entropy_with_logits(D_real_logits, y_real)

    # Fake batch
    z = torch.randn(x_real.size(0), 100, device=device)
    with torch.no_grad():
        x_fake = G(z)
    x_fake = _add_instance_noise(x_fake, inst_noise_std)
    y_fake = torch.zeros(x_real.size(0), 1, device=device)
    D_fake_logits = D(x_fake)
    D_fake_loss = F.binary_cross_entropy_with_logits(D_fake_logits, y_fake)

    D_loss = D_real_loss + D_fake_loss
    D_loss.backward()
    D_optimizer.step()

    real_score = torch.sigmoid(D_real_logits).detach().mean().item()
    return D_loss.item(), real_score


def G_train(batch_size: int,
            G: torch.nn.Module,
            D: torch.nn.Module,
            G_optimizer: torch.optim.Optimizer,
            device: torch.device) -> float:
    """
    Train generator one step with non-saturating loss (log D(G(z))). Discriminator expects logits.
    """
    G.zero_grad()
    z = torch.randn(batch_size, 100, device=device)
    x_fake = G(z)
    # want D to predict "real" (1) for fakes
    y_real = torch.ones(batch_size, 1, device=device)
    D_logits = D(x_fake)
    G_loss = F.binary_cross_entropy_with_logits(D_logits, y_real)
    G_loss.backward()
    G_optimizer.step()
    return G_loss.item()


def save_models(G: torch.nn.Module, D: torch.nn.Module, folder: str) -> None:
    os.makedirs(folder, exist_ok=True)
    torch.save(G.state_dict(), os.path.join(folder, "G.pth"))
    torch.save(D.state_dict(), os.path.join(folder, "D.pth"))


def load_model(G: torch.nn.Module, folder: str, device: torch.device) -> torch.nn.Module:
    ckpt_path = os.path.join(folder, "G.pth")
    ckpt = torch.load(ckpt_path, map_location=device)
    G.load_state_dict({k.replace("module.", ""): v for k, v in ckpt.items()})
    return G
