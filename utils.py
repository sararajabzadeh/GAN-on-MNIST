import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# Differentiable Augmentations (DiffAugment) + ADA utilities
# ============================================================
# - DiffAugment (Zhao et al., NeurIPS'20): color, translation, cutout, applied to BOTH real and fake before D, in a differentiable way.
# - ADA (Karras et al., NeurIPS'20): adjusts augmentation strength dynamically to avoid D overfitting and improve diversity/precision.

def _ensure_nchw(x_flat, channels=1, height=28, width=28):
    """Ensure tensor is (N,C,H,W). Accepts (N,HW) or (N,C,H,W)."""
    if x_flat.dim() == 2:
        return x_flat.view(x_flat.size(0), channels, height, width)
    elif x_flat.dim() == 4:
        return x_flat
    else:
        raise ValueError(f"Unsupported input shape {tuple(x_flat.shape)} for DiffAugment.")

def _to_flat(x_img):
    """Convert (N,C,H,W) to (N, C*H*W) for our MLP-based D."""
    return x_img.view(x_img.size(0), -1)

def _rand_brightness(x):
    """Additive brightness jitter (kept small for MNIST)."""
    b = (torch.rand(x.size(0), 1, 1, 1, device=x.device) - 0.5) * 0.4
    return x + b

def _rand_contrast(x):
    """Multiplicative contrast jitter around 1.0."""
    c = 0.8 + 0.4 * torch.rand(x.size(0), 1, 1, 1, device=x.device)
    mean = x.mean(dim=[2, 3], keepdim=True)
    return (x - mean) * c + mean

def _rand_translation(x, ratio=0.125):
    """Random translation via grid_sample (no pad issues, differentiable)."""
    n, c, h, w = x.shape
    max_shift_x = int(h * ratio + 0.5)
    max_shift_y = int(w * ratio + 0.5)
    shift_x = torch.randint(-max_shift_x, max_shift_x + 1, (n, 1), device=x.device)
    shift_y = torch.randint(-max_shift_y, max_shift_y + 1, (n, 1), device=x.device)

    # affine grid expects normalized shifts in [-1,1]
    tx = shift_y.float() * 2 / max(w - 1, 1)
    ty = shift_x.float() * 2 / max(h - 1, 1)
    theta = torch.zeros(n, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = 1
    theta[:, 1, 1] = 1
    theta[:, 0, 2] = tx.squeeze(1)
    theta[:, 1, 2] = ty.squeeze(1)
    grid = F.affine_grid(theta, size=x.size(), align_corners=False)
    return F.grid_sample(x, grid, padding_mode='zeros', align_corners=False)

def _rand_cutout(x, ratio=0.5):
    """Random square cutout. Uses .item() for slicing safety."""
    n, c, h, w = x.shape
    cut_h = int(h * ratio + 0.5)
    cut_w = int(w * ratio + 0.5)
    cy = torch.randint(0, h, (n, 1), device=x.device)
    cx = torch.randint(0, w, (n, 1), device=x.device)
    y1 = (cy - cut_h // 2).clamp(0, h)
    y2 = (cy + cut_h // 2).clamp(0, h)
    x1 = (cx - cut_w // 2).clamp(0, w)
    x2 = (cx + cut_w // 2).clamp(0, w)
    mask = torch.ones_like(x)
    for i in range(n):
        yi1, yi2 = int(y1[i].item()), int(y2[i].item())
        xi1, xi2 = int(x1[i].item()), int(x2[i].item())
        mask[i, :, yi1:yi2, xi1:xi2] = 0.0
    return x * mask

def build_diffaugment(policy: str, p: float = 1.0):
    """
    Build a callable that applies differentiable augmentations with probability p.
    policy: comma-separated string from {"color","translation","cutout"}
    """
    enabled = [t.strip().lower() for t in policy.split(',') if t.strip()]
    def augment(x_flat):
        if p <= 0.0 or not enabled:
            return x_flat
        # Stochastic application per-batch
        if torch.rand(1, device=x_flat.device).item() > p:
            return x_flat
        x = _ensure_nchw(x_flat)  # (N,1,28,28)
        if 'color' in enabled:
            x = _rand_brightness(x)
            x = _rand_contrast(x)
        if 'translation' in enabled:
            x = _rand_translation(x, ratio=0.125)
        if 'cutout' in enabled:
            x = _rand_cutout(x, ratio=0.25)
        x = x.clamp(-1, 1)  # keep reasonable range after color ops
        return _to_flat(x)  # back to (N,784)
    return augment

class ADAState:
    """
    Minimal ADA controller:
    - Tracks discriminator real-confidence.
    - Adjusts augmentation probability p to keep it near a target.
    """
    def __init__(self, p_init=0.0, target=0.6, kimg=500, interval=4):
        self.p = p_init
        self.target = target
        self.kimg = kimg          # bigger = slower adaptation
        self.interval = interval  # update frequency (in steps)
        self.counter = 0
        self.accum = 0.0
        self.batch_seen = 0

    def update(self, real_pred_probs, batch_size):
        """
        real_pred_probs: sigmoid outputs from D(real) in [0,1]
        We measure how often D says "real" (>0.5) and adapt p accordingly.
        """
        self.batch_seen += batch_size
        sign_real = (real_pred_probs.detach() > 0.5).float().mean().item()
        self.accum += sign_real
        self.counter += 1

        if self.counter % self.interval == 0:
            # StyleGAN2-ADA-inspired adjustment
            adjust = (self.accum / self.interval - self.target) * (self.batch_seen / (self.kimg * 1000.0))
            self.p = float(min(max(self.p + adjust, 0.0), 1.0))
            self.accum = 0.0
            self.batch_seen = 0

    def get_p(self):
        return self.p

# -----------------------------
# Extra stability regularizers
# -----------------------------

def apply_spectral_norm(module: nn.Module):
    """Apply spectral norm to Linear layers (mainly for D)."""
    from torch.nn.utils import spectral_norm
    for m in module.modules():
        if isinstance(m, nn.Linear):
            spectral_norm(m)
    return module

# ============================================================
# Training helpers
# ============================================================

def D_train(x, G, D, D_optimizer, criterion, device,
           augment_fn=None, ada_state: ADAState=None,
           r1_gamma: float = 10.0, label_smoothing: float = 0.1,
           instance_noise_std: float = 0.0):
    """
    Train the discriminator for one step.
    Args keep backward compatibility; new ones are optional:
      - augment_fn: DiffAugment callable (applied to real & fake).
      - ada_state: if given, updates augmentation prob p online.
      - r1_gamma: gradient penalty on D(real) (0 disables).
      - label_smoothing: smooth real/fake labels (helps against overconfidence).
      - instance_noise_std: Gaussian noise on inputs to D (0 disables).
    """
    D.zero_grad()

    # -------- Real samples --------
    x_real = x.to(device)
    if x_real.dim() == 4:
        x_real = x_real.view(x_real.size(0), -1)  # flatten for MLP D
    # Label smoothing: real targets slightly < 1.0
    y_real = torch.ones(x_real.size(0), 1, device=device) * (1.0 - label_smoothing)

    x_real_aug = augment_fn(x_real) if augment_fn is not None else x_real
    if instance_noise_std > 0:
        x_real_aug = x_real_aug + torch.randn_like(x_real_aug) * instance_noise_std
    # Enable gradients on real inputs when using R1 penalty
    x_real_aug.requires_grad_(r1_gamma > 0)

    D_output_real = D(x_real_aug)
    D_real_loss = criterion(D_output_real, y_real)

    # R1 gradient penalty on real (stabilizes D and reduces sharp decision boundaries)
    r1_pen = torch.tensor(0.0, device=device)
    if r1_gamma > 0:
        grad_real = torch.autograd.grad(
            outputs=D_output_real.sum(),
            inputs=x_real_aug,
            create_graph=True
        )[0]
        r1_pen = 0.5 * r1_gamma * grad_real.view(grad_real.size(0), -1).pow(2).sum(1).mean()

    # -------- Fake samples (no grad through G for D step) --------
    z = torch.randn(x_real.size(0), 100, device=device)
    with torch.no_grad():
        x_fake = G(z)
    x_fake_aug = augment_fn(x_fake) if augment_fn is not None else x_fake
    if instance_noise_std > 0:
        x_fake_aug = x_fake_aug + torch.randn_like(x_fake_aug) * instance_noise_std
    # Label smoothing: fake targets slightly > 0.0
    y_fake = torch.zeros(x_real.size(0), 1, device=device) + label_smoothing

    D_output_fake = D(x_fake_aug)
    D_fake_loss = criterion(D_output_fake, y_fake)

    # Optimize D
    D_loss = D_real_loss + D_fake_loss + r1_pen
    D_loss.backward()
    D_optimizer.step()

    # Update ADA using real predictions
    if ada_state is not None:
        ada_state.update(D_output_real.detach(), batch_size=x_real.size(0))

    return D_loss.item()

def G_train(x, G, D, G_optimizer, criterion, device, augment_fn=None):
    """
    Train the generator for one step.
    We apply the same augmentations to G's outputs before feeding D.
    """
    G.zero_grad()
    batch_size = x.size(0)

    z = torch.randn(batch_size, 100, device=device)
    y = torch.ones(batch_size, 1, device=device)  # want D to output 1.0 for fakes

    G_output = G(z)
    G_output_aug = augment_fn(G_output) if augment_fn is not None else G_output
    D_output = D(G_output_aug)
    G_loss = criterion(D_output, y)

    G_loss.backward()
    G_optimizer.step()

    return G_loss.item()

def save_models(G, D, folder):
    """Save both models; unwrap DataParallel transparently."""
    os.makedirs(folder, exist_ok=True)
    G_to_save = G.module if hasattr(G, "module") else G
    D_to_save = D.module if hasattr(D, "module") else D
    torch.save(G_to_save.state_dict(), os.path.join(folder, 'G.pth'))
    torch.save(D_to_save.state_dict(), os.path.join(folder, 'D.pth'))

def load_model(G, folder, device):
    """Load generator weights and strip 'module.' prefixes if any."""
    ckpt_path = os.path.join(folder, 'G.pth')
    ckpt = torch.load(ckpt_path, map_location=device)
    G.load_state_dict({k.replace('module.', ''): v for k, v in ckpt.items()})
    return G
