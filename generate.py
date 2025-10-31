import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial

import numpy as np
import torch
import torchvision
from PIL import Image

from model import Generator
from utils import load_model


def _save_png(img_array: np.ndarray, idx: int, outdir: str) -> None:
    """
    Save a single grayscale image (H, W) in [0,1] to <outdir>/<idx>.png.
    This is intentionally a top-level function so it is picklable by multiprocessing.
    """
    # Clamp + convert to uint8
    img = np.clip(img_array, 0.0, 1.0)
    img = (img * 255.0).astype(np.uint8)
    path = os.path.join(outdir, f"{idx}.png")
    Image.fromarray(img, mode="L").save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate MNIST samples with a trained GAN.")
    parser.add_argument("--batch_size", type=int, default=2048, help="Batch size for generation.")
    parser.add_argument("--n_samples", type=int, default=10000, help="Total number of samples to generate.")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints", help="Directory containing G.pth.")
    parser.add_argument("--outdir", type=str, default="samples", help="Where to save generated images.")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 2, help="Max parallel saving workers.")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Device selection (CUDA > MPS > CPU)
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                          else "cpu")

    # Build and load generator (fixed architecture: 100 -> 28*28)
    g_output_dim = 28 * 28
    G = Generator(g_output_dim).to(device)
    G.eval()
    G = load_model(G, args.ckpt_dir, device)
    G.eval()

    n_saved = 0
    idx_counter = 0  # stable filenames irrespective of batch size

    with torch.no_grad():
        while n_saved < args.n_samples:
            cur_bs = min(args.batch_size, args.n_samples - n_saved)
            z = torch.randn(cur_bs, 100, device=device)
            x = G(z).reshape(cur_bs, 28, 28)  # in [0,1]

            # Move to CPU as small numpy arrays for cheap IPC
            imgs = x.detach().cpu().numpy()

            # Dispatch parallel saves
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futures = []
                for i in range(cur_bs):
                    futures.append(ex.submit(_save_png, imgs[i], idx_counter + i, args.outdir))
                for _ in as_completed(futures):
                    pass  # ensure completion

            n_saved += cur_bs
            idx_counter += cur_bs
