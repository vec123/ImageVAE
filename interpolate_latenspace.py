import torch
import numpy as np
import os
from torchvision.datasets import MNIST
from torchvision.transforms import Compose, Resize, ToTensor
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from models import SimpleResNetEncoder, SimpleResNetDecoder
from trainer_ import VAETrainer

# --------------------------
# Config
# --------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

INTERP_MODE = "slerp"  

resolution = 32
latent_dim = 15
batch_size = 128

start_class = 1
target_class = 3

num_latents_for_estimation = 1000
num_class_samples = 5    # k,l = 1,2,3
num_interp_steps = 10      # i = 1..5

ckpt_folder = "logs/mlp_vae_logs_mnist"

encoder_ckpt = ckpt_folder + "/encoder_500.pt"
decoder_ckpt = ckpt_folder + "/decoder_500.pt"

out_dir = ckpt_folder + "/linear_latent_interpolations"
gauss_dir =  ckpt_folder + "/class_gaussians"
os.makedirs(out_dir, exist_ok=True)
os.makedirs(gauss_dir, exist_ok=True)
# --------------------------
# Dataset
# --------------------------
transform = Compose([
    Resize((resolution, resolution)),
    ToTensor()
])

dataset = MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

# --------------------------
# Load encoder / decoder
# --------------------------
encoder = SimpleResNetEncoder(
    in_channels=1,
    latent_dim=latent_dim,
    hidden_channels=[32, 64, 128]
).to(device)

decoder = SimpleResNetDecoder(
    out_channels=1,
    latent_dim=latent_dim,
    hidden_channels=[32, 64, 128]
).to(device)

encoder.load_state_dict(torch.load(encoder_ckpt, map_location=device))
decoder.load_state_dict(torch.load(decoder_ckpt, map_location=device))

encoder.eval()
decoder.eval()

# --------------------------
# Collect latents by class
# --------------------------
@torch.no_grad()
def collect_latents(digit, max_samples):
    latents = []

    for x, y in loader:
        mask = y == digit
        if mask.sum() == 0:
            continue

        x = x[mask].to(device)
        mu, logvar = encoder(x)
        latents.append(mu.cpu())

        if sum(z.shape[0] for z in latents) >= max_samples:
            break

    return torch.cat(latents, dim=0)[:max_samples]


z_start_all = collect_latents(start_class, num_latents_for_estimation)
z_target_all = collect_latents(target_class, num_latents_for_estimation)

# --------------------------
# Estimate Gaussian per class
# --------------------------
def estimate_gaussian(z):
    mu = z.mean(dim=0)
    cov = np.cov(z.numpy(), rowvar=False)
    cov = torch.from_numpy(cov).float()
    return mu, cov


mu_start, cov_start = estimate_gaussian(z_start_all)
mu_target, cov_target = estimate_gaussian(z_target_all)
# --------------------------
# Save class-conditional Gaussian parameters
# --------------------------

os.makedirs(gauss_dir, exist_ok=True)

torch.save(
    {
        "mu": mu_start,
        "cov": cov_start,
        "label": start_class,
    },
    f"{gauss_dir}/mu_cov_label_{start_class}.pt"
)

torch.save(
    {
        "mu": mu_target,
        "cov": cov_target,
        "label": target_class,
    },
    f"{gauss_dir}/mu_cov_label_{target_class}.pt"
)

# --------------------------
# Sample 3 latents per class
# --------------------------
def sample_gaussian(mu, cov, n):
    dist = torch.distributions.MultivariateNormal(mu, covariance_matrix=cov)
    return dist.sample((n,))


z_start_samples = sample_gaussian(mu_start, cov_start, num_class_samples)
z_target_samples = sample_gaussian(mu_target, cov_target, num_class_samples)

# --------------------------
# Save reconstructions
# --------------------------
@torch.no_grad()
def decode_and_save(z, fname, nrow):
    imgs, _ = decoder(z.to(device))
    save_image(imgs, fname, nrow=nrow)


decode_and_save(
    z_start_samples,
    f"{out_dir}/start_class_{start_class}_recon.png",
    nrow=3
)

decode_and_save(
    z_target_samples,
    f"{out_dir}/target_class_{target_class}_recon.png",
    nrow=3
)

# --------------------------
# Linear interpolation
# --------------------------
def lerp(z0, z1, steps):
    ts = torch.linspace(0, 1, steps)
    return torch.stack([(1 - t) * z0 + t * z1 for t in ts])


def slerp(z0, z1, steps, eps=1e-7):
    """
    Spherical linear interpolation in latent space
    """
    z0_n = z0 / (z0.norm() + eps)
    z1_n = z1 / (z1.norm() + eps)

    dot = torch.clamp(torch.dot(z0_n, z1_n), -1.0, 1.0)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)

    ts = torch.linspace(0, 1, steps)

    if sin_omega < eps:
        # z0 and z1 are almost parallel → fallback to linear
        return lerp(z0, z1, steps)

    return torch.stack([
        (torch.sin((1 - t) * omega) / sin_omega) * z0 +
        (torch.sin(t * omega) / sin_omega) * z1
        for t in ts
    ])


def normalized_lerp(z0, z1, steps):
    """
    Linear interpolation with normalization at each step
    """
    zs = lerp(z0, z1, steps)
    return zs / zs.norm(dim=1, keepdim=True)

def interpolate(z0, z1, steps, mode="linear"):
    if mode == "linear":
        return lerp(z0, z1, steps)
    elif mode == "slerp":
        return slerp(z0, z1, steps)
    elif mode == "normalized_linear":
        return normalized_lerp(z0, z1, steps)
    else:
        raise ValueError(f"Unknown interpolation mode: {mode}")


@torch.no_grad()
def interpolate_and_save(z0, z1, fname):
    z_interp = interpolate(z0, z1, num_interp_steps)
    imgs,_ = decoder(z_interp.to(device))
    save_image(imgs, fname, nrow=num_interp_steps)


for l in range(num_class_samples):
    for k in range(num_class_samples):
        fname = (
            f"{out_dir}/{INTERP_MODE}_interp_"
            f"start{start_class}_l{l+1}_"
            f"target{target_class}_k{k+1}.png"
        )

        interpolate_and_save(
            z_start_samples[l],
            z_target_samples[k],
            fname
        )
