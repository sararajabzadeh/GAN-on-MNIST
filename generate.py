# generate.py
import os, torch
from torchvision.utils import save_image, make_grid
from model import Generator
from utils import load_checkpoint, EMA

@torch.no_grad()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    z_dim, n = 128, 64
    outdir = "outputs"
    os.makedirs(outdir, exist_ok=True)

    # Build G and try to load EMA weights if available (better quality)
    G = Generator(z_dim=z_dim, img_ch=3, base_ch=64, img_size=64).to(device)
    ema = EMA(G, decay=0.999)
    ckpt_path = os.path.join(outdir, "last.ckpt")
    if os.path.isfile(ckpt_path):
        load_checkpoint(ckpt_path, G, ema_G=ema, map_location=device)
        # Prefer EMA params if present
        ema.copy_to(G)

    G.eval()
    z = torch.randn(n, z_dim, 1, 1, device=device)
    imgs = G(z).cpu()

    # Denormalize from [-1,1] to [0,1] for saving
    grid = make_grid((imgs + 1) * 0.5, nrow=8)
    save_image(grid, os.path.join(outdir, "samples.png"))

if __name__ == "__main__":
    main()
