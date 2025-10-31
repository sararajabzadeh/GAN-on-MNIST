import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from tqdm import trange

from model import Generator, Discriminator
from utils import D_train, G_train, save_models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GAN on MNIST.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs for training.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Base learning rate (TTUR: D uses 2x).")
    parser.add_argument("--batch_size", type=int, default=64, help="Mini-batch size.")
    parser.add_argument("--data_dir", type=str, default="./data", help="Where to download/load MNIST.")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Where to save checkpoints.")
    args = parser.parse_args()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                          else "cpu")

    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),  # 0..1
    ])
    train_dataset = datasets.MNIST(root=args.data_dir, train=True, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=torch.cuda.is_available()
    )

    # Models
    mnist_dim = 28 * 28
    G = Generator(g_output_dim=mnist_dim).to(device)
    D = Discriminator(d_input_dim=mnist_dim).to(device)

    # Optimizers (TTUR: D lr=2x G lr)
    G_optimizer = optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    D_optimizer = optim.Adam(D.parameters(), lr=args.lr * 2.0, betas=(0.5, 0.999))

    print("Start training:")
    for epoch in range(1, args.epochs + 1):
        pbar = trange(len(train_loader), desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for i, (x, _) in zip(pbar, train_loader):
            x = x.view(-1, mnist_dim).to(device)

            # One step D, one step G
            d_loss, d_real = D_train(x, G, D, D_optimizer, device=device)
            g_loss = G_train(x.size(0), G, D, G_optimizer, device=device)

            pbar.set_postfix_str(f"D_loss={d_loss:.3f} G_loss={g_loss:.3f} D(real)={d_real:.2f}")

        if epoch % 10 == 0 or epoch == args.epochs:
            save_models(G, D, args.checkpoint_dir)

    print("Training done.")
