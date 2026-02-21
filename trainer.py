import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.cuda.amp import autocast, GradScaler

class VAETrainer:
    def __init__(
        self,
        encoder,
        decoder,
        dataloader,
        optimizer,
        latent_dim,
        beta = 4.0,       
        device=None,
        logger=None,
        save_epoch =500,
        iwae_samples=1,
        start_epoch =0
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.encoder = encoder.to(self.device)
        self.decoder = decoder.to(self.device)
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.beta = beta
        self.latent_dim = latent_dim
        self.logger = logger
        self.save_epoch = save_epoch
        self.K = iwae_samples
        self.start_epoch = start_epoch
        self.scaler = GradScaler(enabled=(self.device == "cuda"))
        if callable(beta):
            self.beta_schedule = beta
            self.beta = None
        else:
            self.beta_schedule = None
            self.beta = beta

        self.LOG_2PI = math.log(2 * math.pi)
    # ----------------------------------------------------
    # Utility: Gaussian log-density per element

    # ----------------------------------------------------
    def encode(self, x):
        return self.encoder(x)         # must output (mu, logvar)

    def decode(self, z):
        return self.decoder(z)         # must output (x_mu, x_logvar)

    # ----------------------------------------------------
    def reparameterize(self, mu, logvar, K=1):
        """
        Returns z of shape (B, K, latent_dim)
        """
        B, D = mu.shape

        mu = mu.unsqueeze(1).expand(B, K, D)
        logvar = logvar.unsqueeze(1).expand(B, K, D)

        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std, mu, logvar

    # ----------------------------------------------------
    def compute_elbo(self, x, x_recon, x_logstd, z, z_mu, z_logstd):
        
        qz = torch.distributions.Normal(z_mu, torch.exp(z_logstd))
        pz = torch.distributions.Normal(0.0, 1.0)
        px = torch.distributions.Normal(x_recon, torch.exp(x_logstd))

        logqz = qz.log_prob(z).sum(dim=(1, 2))
        logpz = pz.log_prob(z).sum(dim=(1, 2))
        kl = -0.5 * (
            1 + z_logstd - z_mu.pow(2) - z_logstd.exp()
        ).sum(dim=(1,2))     # [B,K]

        logpx = px.log_prob(x).sum(dim=(1, 2, 3))
        #logpx = ((x-x_recon)**2).sum()

       # elbo = -logpx + self.beta *  kl
       #elbo = logpx + self.beta *  kl
        elbo = logpx - self.beta *  kl
        loss = -elbo.mean()
        return loss, logpx, kl
    
    # ----------------------------------------------------
    def train_step(self, x):
        """
        Performs either:
        - Standard VAE (K = 1)
        - IWAE (K > 1)
        """
        self.optimizer.zero_grad()
        x = x.to(self.device)
        B = x.shape[0]
        #with autocast(enabled=(self.device == "cuda")):
        with autocast(enabled=False):   
            # -----------------------------
            # 1. Encode
            z_mu, z_logvar = self.encode(x)  
            # 2. Reparameterize
            z, z_mu, z_logvar = self.reparameterize(z_mu, z_logvar, K=self.K)

            # 2. Decode
            x_recon, x_logvar = self.decode(z)
            # 3. Compute ELBOS
        with autocast(enabled=False):  
            loss, recon_loss, kl_loss = self.compute_elbo(x, x_recon, x_logvar, z, z_mu, z_logvar)

        self.optimizer.zero_grad()  
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return loss.mean().item(), recon_loss.mean().item(), kl_loss.mean().item(), x_recon, z

    # ----------------------------------------------------
    def train(self, epochs):
        final_epoch =  self.start_epoch+epochs + 1
        for epoch in range(self.start_epoch, final_epoch):
            if self.beta_schedule:
                self.beta = self.beta_schedule(epoch)  # update beta from schedule
            total_loss = 0
            total_recon = 0
            total_kl = 0

            for x, _ in self.dataloader:
                loss, recon_loss, kl_loss, x_recon, z = self.train_step(x)
                total_loss += loss
                total_recon += recon_loss
                total_kl += kl_loss

            print(f"[Epoch {epoch}/{final_epoch}] "
                  f"Loss: {total_loss/len(self.dataloader):.4f} | "
                  f"Recon: {total_recon/len(self.dataloader):.4f} | "
                  f"KL: {total_kl/len(self.dataloader):.4f}")
            
            if self.logger and epoch%self.save_epoch == 0:
                self.logger.log_latent(
                    z=z[:8],
                    x_input=x[:8].to(self.device),
                    x_output=x_recon[:8],
                    step=epoch
                )

                models = {}
                models["encoder"] = self.encoder
                models["decoder"] = self.decoder
                self.logger.save_models(
                    models,
                    epoch
                )
