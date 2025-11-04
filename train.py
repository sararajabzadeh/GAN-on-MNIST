import os
import argparse
from tqdm import tqdm
import torch
import torch.optim as optim
from torchvision import datasets, transforms

from model import Generator, Discriminator
from utils import (
    D_train, G_train, save_models,
    build_diffaugment, ADAState, apply_spectral_norm,
    PRLoss,
)

def main():
    parser = argparse.ArgumentParser(description='PR-divergence GAN on MNIST.')

    # Core training args
    parser.add_argument("--epochs", type=int, default=200,
                        help="Number of epochs for training.")
    parser.add_argument("--lr", type=float, default=0.0002,
                        help="Base LR if g_lr/d_lr are not given.")
    parser.add_argument("--g_lr", type=float, default=None,
                        help="Generator LR (default: --lr).")
    parser.add_argument("--d_lr", type=float, default=None,
                        help="Discriminator LR (default: --lr).")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Mini-batch size.")
    parser.add_argument("--gpus", type=int, default=1,
                        help="Number of GPUs to use (-1 for all available).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed.")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to dataset. If None, will use $DATA or './data'.")

    # Augmentation / ADA
    parser.add_argument("--diffaug", type=str, default="translation,cutout",
                        help="Comma-separated DiffAug policies.")
    parser.add_argument("--diffaug_p", type=float, default=1.0,
                        help="Base probability for DiffAugment if ADA is off.")
    parser.add_argument("--ada", action="store_true",
                        help="Enable Adaptive Discriminator Augmentation (ADA).")
    parser.add_argument("--ada_target", type=float, default=0.6,
                        help="ADA target for real score.")
    parser.add_argument("--ada_kimg", type=int, default=500,
                        help="ADA speed (thousands of images).")
    parser.add_argument("--ada_interval", type=int, default=4,
                        help="ADA update interval (steps).")

    # Regularization / stability
    parser.add_argument("--sn", action="store_true", default=True,
                        help="Apply spectral norm to D (default: on).")
    parser.add_argument("--r1_gamma", type=float, default=2.0,
                        help="R1 gradient penalty strength on real (0 to disable).")
    parser.add_argument("--instance_noise_std", type=float, default=0.0,
                        help="Std of Gaussian instance noise to D inputs (0 disables).")

    # PR-divergence lambda (trade-off parameter)
    parser.add_argument("--pr_lambda", type=float, default=0.7,
                        help="Lambda parameter for PR-divergence (Chi2-based).")

    # Optional learning-rate decay
    parser.add_argument("--lr_decay", type=float, default=1.0,
                        help="Exponential LR decay per epoch (1.0 disables).")

    args = parser.parse_args()

    # Set reproducibility
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # Device selection
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using device: CUDA")
        if args.gpus == -1:
            args.gpus = torch.cuda.device_count()
            print(f"Using {args.gpus} GPUs.")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using device: MPS (Apple Metal)")
    else:
        device = torch.device("cpu")
        print("Using device: CPU")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # Paths & data
    os.makedirs('checkpoints', exist_ok=True)
    data_path = args.data_path or os.getenv('DATA') or "data"
    to_download = not os.path.isdir(os.path.join(data_path, "MNIST"))

    print('Dataset loading...')
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,), std=(0.5,))
    ])
    train_dataset = datasets.MNIST(root=data_path, train=True, transform=transform, download=to_download)
    test_dataset = datasets.MNIST(root=data_path, train=False, transform=transform, download=to_download)

    num_workers = min(8, os.cpu_count() or 4)
    pin_memory = True if device.type == "cuda" else False
    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    print('Dataset loaded.')

    # Models
    print('Model loading...')
    mnist_dim = 784
    G = Generator(g_output_dim=mnist_dim).to(device)
    D = Discriminator(d_input_dim=mnist_dim).to(device)

    # EMA generator (kept on single device)
    G_ema = Generator(g_output_dim=mnist_dim).to(device)
    G_ema.load_state_dict(G.state_dict())
    ema_decay = 0.999

    # Spectral normalization on D
    if args.sn:
        D = apply_spectral_norm(D)

    # Multi-GPU for G and D
    if args.gpus and args.gpus > 1 and device.type == "cuda":
        G = torch.nn.DataParallel(G)
        D = torch.nn.DataParallel(D)
        # G_ema stays single-GPU for saving / generation

    print('Model loaded.')

    # Optimizers (TTUR-ready)
    g_lr = args.lr if args.g_lr is None else args.g_lr
    d_lr = args.lr if args.d_lr is None else args.d_lr
    G_optimizer = optim.Adam(G.parameters(), lr=g_lr, betas=(0.5, 0.999))
    D_optimizer = optim.Adam(D.parameters(), lr=d_lr, betas=(0.5, 0.999))

    # Optional schedulers
    if args.lr_decay < 1.0:
        g_sched = optim.lr_scheduler.ExponentialLR(G_optimizer, gamma=args.lr_decay)
        d_sched = optim.lr_scheduler.ExponentialLR(D_optimizer, gamma=args.lr_decay)
    else:
        g_sched = d_sched = None

    # PR-divergence generator loss
    pr_loss = PRLoss(lam=args.pr_lambda).to(device)

    # DiffAugment & ADA setup
    ada_state = None
    if args.ada:
        ada_state = ADAState(p_init=0.0, target=args.ada_target,
                             kimg=args.ada_kimg, interval=args.ada_interval)
        current_p = 0.0
    else:
        current_p = args.diffaug_p

    augment_fn = build_diffaugment(args.diffaug, p=current_p) if args.diffaug.strip() else None

    # ======================
    #  Training loop
    # ======================
    print('Start training:')
    n_epoch = args.epochs
    for epoch in range(1, n_epoch + 1):
        G.train(); D.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{n_epoch}")
        for x, _ in pbar:
            # If ADA is on, rebuild augment_fn when p changes
            if args.ada and augment_fn is not None:
                new_p = ada_state.get_p()
                if abs(new_p - current_p) > 1e-6:
                    current_p = new_p
                    augment_fn = build_diffaugment(args.diffaug, p=current_p)

            # D step (Chi^2 f-GAN + R1 + DiffAug)
            d_loss = D_train(
                x, G, D, D_optimizer, device,
                augment_fn=augment_fn, ada_state=ada_state,
                r1_gamma=args.r1_gamma,
                instance_noise_std=args.instance_noise_std
            )

            # G step (PR-divergence)
            g_loss = G_train(
                x, G, D, G_optimizer, device,
                augment_fn=augment_fn, pr_loss=pr_loss
            )

            # EMA update: G_ema = ema_decay * G_ema + (1 - ema_decay) * G
            with torch.no_grad():
                g_params = G.module.parameters() if hasattr(G, "module") else G.parameters()
                ema_params = G_ema.parameters()
                for p_ema, p in zip(ema_params, g_params):
                    p_ema.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)

            pbar.set_postfix({
                'D_loss': f"{d_loss:.3f}",
                'G_loss': f"{g_loss:.3f}",
                'p': f"{current_p:.3f}" if augment_fn is not None else "0.000"
            })

        # Step LR schedulers once per epoch (if enabled)
        if g_sched is not None:
            g_sched.step()
            d_sched.step()

        # Save checkpoints periodically and at the end
        if epoch % 10 == 0 or epoch == n_epoch:
            ckpt_dir = 'checkpoints'
            save_models(G, D, ckpt_dir)
            # Save EMA generator
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(G_ema.state_dict(), os.path.join(ckpt_dir, 'G_ema.pth'))

    print('Training done.')

if __name__ == '__main__':
    main()
