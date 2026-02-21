# logger.py
import os
import torch
import matplotlib.pyplot as plt

class Logger:
    def __init__(self, log_dir="logs", display_images=False):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        self.d_losses = []
        self.g_losses = []

        self.display_images = display_images  # whether to show plots inline

    # -----------------------------
    def log_loss(self, d_loss, g_loss):
        self.d_losses.append(d_loss)
        self.g_losses.append(g_loss)

    # -----------------------------
    def plot_loss(self):
        plt.figure(figsize=(6, 4))
        plt.plot(self.d_losses, label="D Loss")
        plt.plot(self.g_losses, label="G Loss")
        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.legend()
        plt.title("Loss Progression")
        path = os.path.join(self.log_dir, "loss.png")
        plt.savefig(path)
        if self.display_images:
            plt.show()
        plt.close()

    # -----------------------------
    def log_latent(self, z, x_input, x_output, step=None):
        """
        z: list of style vectors (w_list)
        x_input: real images
        x_output: generated images
        """
        # Save latent info
        latent_path = os.path.join(self.log_dir, f"latents_step_{step}.pt" if step else "latents.pt")
        torch.save({"z": z, "x_input": x_input, "x_output": x_output}, latent_path)

        # Save and optionally display images
        self._save_image_grid(x_output, f"generated_step_{step}" if step else "generated")
        self._save_image_grid(x_input, f"real_step_{step}" if step else "real")

    # -----------------------------
    def _save_image_grid(self, images, name, nrow=4):
        if isinstance(images, list):
            # if list of style vectors, skip plotting
            return

        if images.requires_grad:
            images = images.detach()

        if images.ndim == 2:  # flattened MNIST [B, 28*28]
            images = images.view(-1, 1, 28, 28)

        B, C, H, W = images.shape
        n_images = min(B, 16)
        images = images[:n_images]

        # make grid
        rows = (n_images + nrow - 1) // nrow
        grid = torch.zeros(rows * H, nrow * W)

        for idx in range(n_images):
            i = idx // nrow
            j = idx % nrow
            grid[i * H:(i + 1) * H, j * W:(j + 1) * W] = images[idx, 0]

        plt.figure(figsize=(nrow, rows))
        plt.imshow(grid.cpu().numpy(), cmap="gray")
        plt.axis("off")
        plt.tight_layout()

        path = os.path.join(self.log_dir, f"{name}.png")
        plt.savefig(path)
        if self.display_images:
            plt.show()
        plt.close()

    # -----------------------------
    def save_models(self, models_dict, step):
        for name, model in models_dict.items():
            if model is None:
                continue
            path = os.path.join(self.log_dir, f"{name}_{step}.pt")
            torch.save(model.state_dict(), path)

    # -----------------------------
    def save_loss(self):
        torch.save({"d_losses": self.d_losses, "g_losses": self.g_losses},
                   os.path.join(self.log_dir, "losses.pt"))
