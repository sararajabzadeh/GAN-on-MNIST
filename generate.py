import torch 
import torchvision
import os
import argparse

from model import Generator
from utils import load_model

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate MNIST samples with a trained GAN.')
    parser.add_argument("--batch_size", type=int, default=2048,
                        help="Batch size used per generation step.")
    parser.add_argument("--bacth_size", dest="batch_size", type=int,
                        help="Alias for --batch_size (kept for README typo compatibility).")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints",
                        help="Directory containing G.pth.")
    parser.add_argument("--n_samples", type=int, default=10000,
                        help="Total number of samples to generate.")
    parser.add_argument("--outdir", type=str, default="samples",
                        help="Where to save generated PNGs.")
    args = parser.parse_args()

    # Select device (CUDA > MPS > CPU)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using device: CUDA")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using device: MPS (Apple Metal)")
    else:
        device = torch.device("cpu")
        print("Using device: CPU")

    print('Model Loading...')
    # Generator outputs MNIST-sized flattened vectors in [-1,1] (tanh at the end)
    mnist_dim = 784
    model = Generator(g_output_dim=mnist_dim).to(device)

    # Prefer EMA weights if available
    ema_path = os.path.join(args.checkpoint_dir, 'G_ema.pth')
    if os.path.exists(ema_path):
        ckpt = torch.load(ema_path, map_location=device)
        print("Loaded EMA generator weights (G_ema.pth).")
        model.load_state_dict({k.replace('module.', ''): v for k, v in ckpt.items()})
    else:
        model = load_model(model, args.checkpoint_dir, device)
        print("Loaded plain generator weights via load_model().")

    # Allow multi-GPU inference via DataParallel if present
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    model.eval()
    print('Model loaded.')

    print('Start Generating')
    os.makedirs(args.outdir, exist_ok=True)

    # Generate exactly n_samples (10000) images in batches
    n_samples = 0
    with torch.no_grad():
        while n_samples < args.n_samples:
            bs = min(args.batch_size, args.n_samples - n_samples)
            z = torch.randn(bs, 100, device=device)
            x = model(z)                   # (bs, 784), in [-1,1]
            x = x.reshape(bs, 1, 28, 28)   # reshape to (N, C=1, H=28, W=28)

            # Save one PNG per image
            for k in range(x.shape[0]):
                if n_samples < args.n_samples:
                    # normalize=True + value_range keeps proper visualization for tanh outputs
                    torchvision.utils.save_image(
                        x[k:k+1],
                        os.path.join(args.outdir, f'{n_samples}.png'),
                        normalize=True, value_range=(-1, 1)
                    )
                    n_samples += 1

    print(f'Done. Saved {n_samples} images to {args.outdir}.')
