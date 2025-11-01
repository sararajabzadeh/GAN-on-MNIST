# model.py
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm as SN

# Small DCGAN-like blocks as placeholders.
# We only add SpectralNorm to the Discriminator by default (Miyato et al., 2018).

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1 or classname.find("Linear") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if getattr(m, "bias", None) is not None:
            nn.init.zeros_(m.bias.data)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.zeros_(m.bias.data)

class Generator(nn.Module):
    def __init__(self, z_dim=128, img_ch=3, base_ch=64, img_size=64):
        super().__init__()
        self.img_size = img_size
        s = img_size // 16  # assumes size divisible by 16
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, base_ch * 8, s, 1, 0, bias=False),
            nn.BatchNorm2d(base_ch * 8),
            nn.ReLU(True),

            nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_ch * 4),
            nn.ReLU(True),

            nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_ch * 2),
            nn.ReLU(True),

            nn.ConvTranspose2d(base_ch * 2, base_ch, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(True),

            nn.ConvTranspose2d(base_ch, img_ch, 4, 2, 1, bias=False),
            nn.Tanh(),  # outputs in [-1, 1]
        )
        self.apply(weights_init)

    def forward(self, z):
        return self.net(z)

class Discriminator(nn.Module):
    def __init__(self, img_ch=3, base_ch=64, img_size=64, spectral_norm=True):
        super().__init__()
        conv = lambda c_in, c_out, k, s, p: nn.Conv2d(c_in, c_out, k, s, p, bias=False)

        def maybe_sn(m):
            return SN(m) if spectral_norm else m

        self.net = nn.Sequential(
            maybe_sn(conv(img_ch, base_ch, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),

            maybe_sn(conv(base_ch, base_ch * 2, 4, 2, 1)),
            nn.BatchNorm2d(base_ch * 2),
            nn.LeakyReLU(0.2, inplace=True),

            maybe_sn(conv(base_ch * 2, base_ch * 4, 4, 2, 1)),
            nn.BatchNorm2d(base_ch * 4),
            nn.LeakyReLU(0.2, inplace=True),

            maybe_sn(conv(base_ch * 4, base_ch * 8, 4, 2, 1)),
            nn.BatchNorm2d(base_ch * 8),
            nn.LeakyReLU(0.2, inplace=True),

            maybe_sn(conv(base_ch * 8, 1, 4, 1, 0)),
        )
        self.apply(weights_init)

    def forward(self, x):
        return self.net(x).view(-1)
