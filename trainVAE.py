# train_vae_mnist.py
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
import torch.optim as optim
import torch
from trainer import VAETrainer
from logger import Logger
from DSprites import DSpritesDataset
from torchvision.transforms import Compose, Resize, ToTensor, Lambda
from PIL import Image
from models import SimpleResNetDecoder, SimpleResNetEncoder, ResidualMLP, MLP
from torch.utils.data import Subset
import numpy as np
import math
from torchvision.transforms import RandomRotation

class DSpritesToPIL:
    def __call__(self, x):
        return Image.fromarray(
            (x.squeeze(0).numpy() * 255).astype("uint8")
        ).convert("L")

        
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(torch.cuda.is_available())  
    print(torch.cuda.device_count())   
    print(torch.cuda.get_device_name(0)) 

    # --------------------------
    # Hyperparams
    # --------------------------
    resolution = 32
    num_epochs = 1000
    latent_dim = 15  
    beta = 10.0
    N = 40
    use_subset = True
    DATASET = "mnist" 
    load_model = False
    ckpt_folder = r"logs\test"
    ckpt_epoch = 0
    save_epochs = 100
    # --------------------------
    # Dataset
    # --------------------------
    dsprite_transform = Compose([
        DSpritesToPIL(),   # ✅ picklable
        Resize((resolution, resolution)),
        ToTensor()
    ])

    mnist_transform = Compose([
        Resize((resolution,resolution)),  
        ToTensor(),      
    ])

    rotated_mnist_transform = Compose([
        Resize((resolution, resolution)),
        RandomRotation(degrees=(0, 360)),
        ToTensor(),
    ])


    if DATASET == "mnist":
        dataset = MNIST(root="data", train=True, download=True, transform=mnist_transform)
        image_dim = resolution * resolution
        img_shape = (1,resolution,resolution)
    elif DATASET == "rotated_mnist":
        dataset = MNIST(root="data", train=True, download=True, transform=rotated_mnist_transform)
        image_dim = resolution * resolution
        img_shape = (1,resolution,resolution)
    elif DATASET == "dsprites":
        dataset = DSpritesDataset(root="data/dsprites", download=True, transform=dsprite_transform)
        print(dataset[0][0].shape)
        image_dim = resolution * resolution        
        img_shape = (1,resolution,resolution)
    else:
        raise ValueError(f"Unknown dataset: {DATASET}")

    if use_subset:
            indices = np.random.choice(len(dataset), N, replace=False)
            dataset = Subset(dataset, indices)
    loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=True, persistent_workers=False)

    # --------------------------
    # Models
    # --------------------------
    encoder = SimpleResNetEncoder(in_channels=1, latent_dim=latent_dim,  hidden_channels=[32,64,128])
    encoder.to(device)

    decoder = SimpleResNetDecoder(out_channels=1, latent_dim=latent_dim,  hidden_channels=[32,64,128])
    decoder.to(device)



    # --------------------------
    # Optimizer
    # --------------------------
    optimizer = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3)

    def load_checkpoint(encoder, decoder, ckpt_folder="", ckpt_epoch=0, device="cpu"):
        encoder_path = f"{ckpt_folder}/encoder_{ckpt_epoch}.pt"
        decoder_path = f"{ckpt_folder}/decoder_{ckpt_epoch}.pt"

        encoder_state = torch.load(encoder_path, map_location=device)
        decoder_state = torch.load(decoder_path, map_location=device)

        encoder.load_state_dict(encoder_state)
        decoder.load_state_dict(decoder_state)

        print(f"Loaded encoder & decoder from epoch {ckpt_epoch}")
        return encoder, decoder

    # --------------------------
    # Load from checkpoint if exists
    # --------------------------
    if load_model:
        encoder, decoder = load_checkpoint(
            encoder,
            decoder,
            ckpt_folder,
            ckpt_epoch,
            device=device
        )
    # --------------------------
    # Logger
    # --------------------------
    logger = Logger(log_dir=f"{ckpt_folder}_{DATASET}")

    # --------------------------
    # Schedule
    # --------------------------
    beta_schedule = lambda epoch: min(0.0001, epoch / 60000.0)
    def beta_exponential(epoch, max_beta=1.0, rate=0.1):
        """
        Exponential approach to max_beta: beta = max_beta * (1 - exp(-rate * epoch))
        """
        return max_beta * (1 - math.exp(-rate * epoch))
    def beta_cosine(epoch, max_beta=1.0, warmup=5000):
        """
        Cosine ramp from 0 → max_beta over `warmup` epochs, then stays at max_beta.
        """
        if epoch < warmup:
            return max_beta * 0.5 * (1 - math.cos(math.pi * epoch / warmup))
        else:
            return max_beta
    # --------------------------
    # Trainer
    # --------------------------
    trainer = VAETrainer(
        encoder=encoder,
        decoder=decoder,
        dataloader=loader,
        optimizer=optimizer,
        latent_dim=latent_dim,
        beta = beta,
        logger=logger,
        # img_shape = img_shape,
        device = device,
        start_epoch=ckpt_epoch,
        save_epoch = save_epochs
    )

    # --------------------------
    # Train
    # --------------------------
    print("training started:")
    trainer.train(epochs=num_epochs)


if __name__ == "__main__":
    main()