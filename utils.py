# utils.py
import math, os, random, time
from typing import Iterable, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ---------------------------
# Repro, speed, and loader utils
# ---------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def setup_speed():
    # Fast kernels; keeps numerics good for GANs
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

def get_dataloader(dataset, batch_size: int, shuffle: bool = True):
    # Multithreaded, pinned-memory data loading
    num_workers = max(2, os.cpu_count() // 2)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        drop_last=True,
    )

def to_device(x, device):
    if isinstance(x, (list, tuple)):
        return [to_device(t, device) for t in x]
    return x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)

# ---------------------------
# Checkpoint helpers
# ---------------------------
def save_checkpoint(path, G, D, g_opt, d_opt, scaler=None, ema_G=None, step: int = 0):
    ckpt = {
        "G": G.state_dict(),
        "D": D.state_dict(),
        "g_opt": g_opt.state_dict() if g_opt else None,
        "d_opt": d_opt.state_dict() if d_opt else None,
        "scaler": scaler.state_dict() if scaler else None,
        "step": step,
        "ema_G": ema_G.state_dict() if ema_G else None,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(ckpt, path)

def load_checkpoint(path, G, D=None, g_opt=None, d_opt=None, scaler=None, ema_G=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    G.load_state_dict(ckpt["G"], strict=False)
    if D is not None and ckpt.get("D"):
        D.load_state_dict(ckpt["D"], strict=False)
    if g_opt is not None and ckpt.get("g_opt"):
        g_opt.load_state_dict(ckpt["g_opt"])
    if d_opt is not None and ckpt.get("d_opt"):
        d_opt.load_state_dict(ckpt["d_opt"])
    if scaler is not None and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    if ema_G is not None and ckpt.get("ema_G"):
        ema_G.load_state_dict(ckpt["ema_G"])
    return ckpt.get("step", 0)

# ---------------------------
# DiffAugment (Zhao et al., 2020)
# ---------------------------
# Policy: comma-separated string from {"color","translation","cutout"}
DEFAULT_DIFFAUG_POLICY = "color,translation,cutout"

def _rand_brightness(x):
    # x in [-1,1]; add small bias
    return x + (torch.rand(x.size(0), 1, 1, 1, device=x.device) - 0.5) * 0.2

def _rand_saturation(x):
    # scale deviation from mean
    mean = x.mean(dim=1, keepdim=True)
    scale = torch.rand(x.size(0), 1, 1, 1, device=x.device) * 0.8 + 0.6
    return (x - mean) * scale + mean

def _rand_contrast(x):
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    scale = torch.rand(x.size(0), 1, 1, 1, device=x.device) * 0.8 + 0.6
    return (x - mean) * scale + mean

def _color(x):      # differentiable color jitter
    x = _rand_brightness(x)
    x = _rand_saturation(x)
    x = _rand_contrast(x)
    return x.clamp(-1, 1)

def _translation(x, ratio=0.125):  # differentiable integer shift via circular pad + crop
    b, c, h, w = x.shape
    shift_x = (torch.randint(int(h * ratio) * 2 + 1, (b,), device=x.device) - int(h * ratio))
    shift_y = (torch.randint(int(w * ratio) * 2 + 1, (b,), device=x.device) - int(w * ratio))
    grid_batch, base_grid = [], F.pad(x, (w, w, h, h), mode="reflect")
    for i in range(b):
        xs, ys = shift_x[i].item(), shift_y[i].item()
        grid = base_grid[i : i + 1, :, h + xs : h + xs + h, w + ys : w + ys + w]
        grid_batch.append(grid)
    return torch.cat(grid_batch, dim=0)

def _cutout(x, ratio=0.5):
    b, c, h, w = x.shape
    cut_h = int(h * ratio * torch.rand(1, device=x.device).item())
    cut_w = int(w * ratio * torch.rand(1, device=x.device).item())
    cy = torch.randint(0, h - cut_h + 1, (b,), device=x.device)
    cx = torch.randint(0, w - cut_w + 1, (b,), device=x.device)
    mask = torch.ones((b, 1, h, w), device=x.device)
    for i in range(b):
        mask[i, :, cy[i] : cy[i] + cut_h, cx[i] : cx[i] + cut_w] = 0.0
    return x * mask

_AUGS = {
    "color": _color,
    "translation": _translation,
    "cutout": _cutout,
}

def diffaugment(x, policy: str = DEFAULT_DIFFAUG_POLICY):
    if not policy:
        return x
    for p in policy.split(","):
        p = p.strip().lower()
        if p in _AUGS:
            x = _AUGS[p](x)
    return x

# ---------------------------
# Simple EMA wrapper for G
# ---------------------------
class EMA:
    def __init__(self, model: nn.Module, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.device = next(model.parameters()).device

    def update(self, model: nn.Module):
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if k in self.shadow:
                    self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
                else:
                    self.shadow[k] = v.detach().clone()

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        self.shadow = sd

    def copy_to(self, model: nn.Module):
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if k in self.shadow:
                    v.copy_(self.shadow[k].to(v.device))
