import torch
import os
from tqdm import trange
import argparse
from torchvision import datasets, transforms
import torch.nn as nn
import torch.optim as optim
from model import Generator, Discriminator, DiscriminatorLSGAN
from utils import D_train, G_train, D_train_lsgan, G_train_lsgan, save_models
from tqdm import tqdm

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train GAN on MNIST.')
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs for training.")
    parser.add_argument("--lr", type=float, default=0.0002, help="Learning rate.")
    parser.add_argument("--batch_size", type=int, default=64, help="Size of mini-batches for SGD.")
    parser.add_argument("--gpus", type=int, default=-1, help="Number of GPUs to use (-1 for all available).")
    args = parser.parse_args()

    to_download=False
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_type = "cuda"
        print(f"Using device: CUDA")
        # Use all available GPUs if args.gpus is -1
        if args.gpus == -1:
            args.gpus = torch.cuda.device_count()
            print(f"Using {args.gpus} GPUs.")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        device_type = "mps"
        print(f"Using device: MPS (Apple Metal)")
    else:
        device = torch.device("cpu")
        device_type = "cpu"
        print(f"Using device: CPU")
        

    

    # Create directories
    os.makedirs('checkpoints', exist_ok=True)
    data_path = os.getenv('DATA')
    if data_path is None:
        data_path = "data"
        to_download = True
    # Data Pipeline
    print('Dataset loading...')
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,), std=(0.5,))
    ])
    train_dataset = datasets.MNIST(root=data_path, train=True, transform=transform, download=to_download)
    test_dataset = datasets.MNIST(root=data_path, train=False, transform=transform, download=to_download)

    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,  # Use multiple workers for data loading
        pin_memory=True  # Faster data transfer to GPU
    )
    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    print('Dataset loaded.')

    # Model setup
    method = "lsgan"
    # "vanilla" to choose the initial GAN loss
    
    print('Model loading...')
    mnist_dim = 784
    G = Generator(g_output_dim=mnist_dim).to(device)
    if method == "vanilla":
        D = Discriminator(mnist_dim).to(device)
    elif method == "lsgan":
        D = DiscriminatorLSGAN(mnist_dim).to(device)

    # Wrap models in DataParallel if multiple GPUs are available
    if args.gpus > 1:
        G = torch.nn.DataParallel(G)
        D = torch.nn.DataParallel(D)
    print('Model loaded.')
    
    # Loss and optimizers

    if method == "vanilla":
        criterion = nn.BCELoss()
    elif method == "lsgan":
        criterion = nn.MSELoss()
    G_optimizer = optim.Adam(G.parameters(), lr=args.lr)

    if method == "lsgan":
        D_optimizer = optim.Adam(D.parameters(), lr=args.lr * 0.005)  # Slow down D
    else:
        D_optimizer = optim.Adam(D.parameters(), lr=args.lr)

    # add tqdm
    if method == "vanilla":
        print('Start training vanilla GAN:')
        n_epoch = args.epochs
        for epoch in range(1, n_epoch + 1):
            loop = tqdm(train_loader, desc=f"Epoch {epoch}/{n_epoch}")
            for batch_idx, (x, _) in enumerate(loop):
                x = x.view(-1, mnist_dim).to(device)
                D_loss = D_train(x, G, D, D_optimizer, criterion, device)
                G_loss = G_train(x, G, D, G_optimizer, criterion, device)
                loop.set_postfix(D_loss=f'{D_loss:.4f}', G_loss=f'{G_loss:.4f}')
            if epoch % 10 == 0:
                save_models(G, D, 'checkpoints')

    elif method == "lsgan":
        print('Start training LSGAN:')
        n_epoch = args.epochs
        for epoch in range(1, n_epoch + 1):
            loop = tqdm(train_loader, desc=f"Epoch {epoch}/{n_epoch}")
            for batch_idx, (x, _) in enumerate(loop):
                x = x.view(-1, mnist_dim).to(device)
                
                # Update D only every 3 batches to slow down D
                if batch_idx % 3 == 0:
                    D_loss = D_train_lsgan(x, G, D, D_optimizer, criterion, device)
                
                G_loss = G_train_lsgan(x, G, D, G_optimizer, criterion, device)
                loop.set_postfix(D_loss=f'{D_loss:.4f}', G_loss=f'{G_loss:.4f}')
            if epoch % 10 == 0:
                save_models(G, D, 'checkpoints')
    print('Training done.')
