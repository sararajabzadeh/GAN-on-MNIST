# train.py
import argparse, os, math, time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler

from utils import (
    set_seed, setup_speed, get_dataloader, to_device,
    diffaugment, DEFAULT_DIFFAUG_POLICY, save_checkpoint, load_checkpoint, EMA
)
from model import Generator, Discriminator

# Placeholder dataset import. Replace with your real dataset import if already present.
# The structure/calls stay the same; only internals modified.
from torchvision import datasets, transforms

def build_dataset(img_size=64):
    # Example: CIFAR10; adapt to your dataset if your original code already does so.
    # Keep normalization to [-1, 1] to match Tanh in G.
    tfm = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])
    # If your project already builds a dataset, keep that and ignore this fallback.
    return datasets.CIFAR10(root="./data", train=True, download=True, transform=tfm)

def train(args):
    set_seed(42)
    setup_speed()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    z_dim, img_size = 128, 64

    # Models
    G = Generator(z_dim=z_dim, img_ch=3, base_ch=64, img_size=img_size).to(device).to(memory_format=torch.channels_last)
    D = Discriminator(img_ch=3, base_ch=64, img_size=img_size, spectral_norm=True).to(device).to(memory_format=torch.channels_last)

    # Optional multi-GPU (DataParallel) without changing CLI
    if args.gpus and args.gpus > 1 and torch.cuda.device_count() >= args.gpus:
        G = nn.DataParallel(G, device_ids=list(range(args.gpus)))
        D = nn.DataParallel(D, device_ids=list(range(args.gpus)))

    # Optimizers
    g_opt = optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    d_opt = optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    # AMP scaler for speed
    scaler_g, scaler_d = GradScaler(enabled=True), GradScaler(enabled=True)

    # EMA of G for better quality at inference
    ema_G = EMA(G.module if isinstance(G, nn.DataParallel) else G, decay=0.999)

    # Dataset & Loader (multithreaded)
    dataset = build_dataset(img_size=img_size)
    loader = get_dataloader(dataset, batch_size=args.batch_size, shuffle=True)

    # Optionally resume
    start_step = 0
    if args.resume and os.path.isfile(args.resume):
        start_step = load_checkpoint(args.resume, G, D, g_opt, d_opt, scaler_g, ema_G, map_location=device)

    criterion = nn.BCEWithLogitsLoss()

    # Labels
    real_label, fake_label = 1.0, 0.0

    # Training loop
    step = start_step
    for epoch in range(args.epochs):
        for real, _ in loader:
            bs = real.size(0)
            real = to_device(real, device)

            # Train Discriminator
            z = torch.randn(bs, 128, 1, 1, device=device)
            with autocast(enabled=True):
                fake = G(z).detach()

                # Apply DiffAugment to both real and fake
                real_aug = diffaugment(real, policy=DEFAULT_DIFFAUG_POLICY)
                fake_aug = diffaugment(fake,  policy=DEFAULT_DIFFAUG_POLICY)

                D_real = D(real_aug)
                D_fake = D(fake_aug)

                d_loss_real = criterion(D_real, torch.full((bs,), real_label, device=device))
                d_loss_fake = criterion(D_fake, torch.full((bs,), fake_label, device=device))
                d_loss = d_loss_real + d_loss_fake

            d_opt.zero_grad(set_to_none=True)
            scaler_d.scale(d_loss).backward()
            scaler_d.step(d_opt)
            scaler_d.update()

            # Train Generator
            z = torch.randn(bs, 128, 1, 1, device=device)
            with autocast(enabled=True):
                fake = G(z)
                fake_aug = diffaugment(fake, policy=DEFAULT_DIFFAUG_POLICY)
                D_fake_for_G = D(fake_aug)
                g_loss = criterion(D_fake_for_G, torch.full((bs,), real_label, device=device))

            g_opt.zero_grad(set_to_none=True)
            scaler_g.scale(g_loss).backward()
            scaler_g.step(g_opt)
            scaler_g.update()

            # EMA update
            ema_G.update(G.module if isinstance(G, nn.DataParallel) else G)

            step += 1

            if step % 100 == 0 and (not hasattr(args, "no_log") or not args.no_log):
                print(f"[{epoch+1}/{args.epochs}] step {step} | d_loss {d_loss.item():.3f} | g_loss {g_loss.item():.3f}")

        # Save per-epoch
        if args.outdir:
            save_checkpoint(os.path.join(args.outdir, "last.ckpt"), 
                            G.module if isinstance(G, nn.DataParallel) else G,
                            D.module if isinstance(D, nn.DataParallel) else D,
                            g_opt, d_opt, scaler_g, ema_G, step)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--outdir", type=str, default="outputs")
    args = p.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train(args)
