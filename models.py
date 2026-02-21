import torch
import torch.nn as nn
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    """
    Generic MLP given a list of layer sizes:
    [in_dim, hidden1, hidden2, ..., out_dim]
    Uses ReLU activations except final layer.
    """
    def __init__(self, layers):
        super().__init__()
        self.is_mlp = True

        assert len(layers) >= 2, "At least input and output needed."

        modules = []
        for i in range(len(layers) - 1):
            in_dim  = layers[i]
            out_dim = layers[i + 1]

            modules.append(nn.Linear(in_dim, out_dim))

            # Add ReLU except for final layer
            if i < len(layers) - 2:
                modules.append(nn.ReLU(inplace=True))

        self.net = nn.Sequential(*modules)

    def forward(self, x):
        return self.net(x)

class MLPResidualBlock(nn.Module):
    """
    A 2-layer residual block:
        x -> Linear -> ReLU -> Linear -> +skip
    If dimensions differ, a linear projection is used for the skip.
    """
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.act = nn.ReLU(inplace=True)

        # Project skip if needed
        self.proj = None
        if in_dim != out_dim:
            self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        identity = x
        out = self.act(self.fc1(x))
        out = self.fc2(out)

        if self.proj is not None:
            identity = self.proj(identity)

        return self.act(out + identity)


class ResidualMLP(nn.Module):
    """
    MLP with residual connections. Can be initialized as:
        ResidualMLP(in_dim, out_dim, hidden_channels=[...])
    """
    def __init__(self, in_dim, out_dim, hidden_channels=None):
        super().__init__()
        if hidden_channels is None:
            hidden_channels = []

        # Build full layer list: [in_dim, h1, h2, ..., out_dim]
        layers = [in_dim] + hidden_channels

        blocks = []
        for i in range(len(layers) - 1):
            blocks.append(MLPResidualBlock(layers[i], layers[i + 1]))

        self.net = nn.Sequential(*blocks)
        self.final = nn.Linear(hidden_channels[-1], out_dim)
    def forward(self, x):
        h = self.net(x)
        out = self.final(h)
        return out

    
class Discriminator(nn.Module):
    """
    Discriminator with ReLUs everywhere except final Sigmoid output.
    """
    def __init__(self, layers):
        super().__init__()
        assert len(layers) >= 2

        modules = []
        for i in range(len(layers) - 1):
            in_dim  = layers[i]
            out_dim = layers[i + 1]

            modules.append(nn.Linear(in_dim, out_dim))

            # ReLU for hidden layers, Sigmoid on final layer
            if i < len(layers) - 2:
                modules.append(nn.ReLU(inplace=True))
            else:
                modules.append(nn.Sigmoid())

        self.net = nn.Sequential(*modules)

    def forward(self, x):
        return self.net(x)

class ResidualBlockEnc(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Skip connection
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class SimpleResNetEncoder(nn.Module):
    def __init__(self, in_channels=1, latent_dim=64, hidden_channels=[32, 64, 128]):
        super().__init__()

        self.latent_dim = latent_dim
        layers = []
        prev_ch = in_channels
        for ch in hidden_channels:
            layers.append(ResidualBlockEnc(prev_ch, ch, stride=2))  # downsample by 2
            prev_ch = ch
        self.res_blocks = nn.Sequential(*layers)

        # Global pooling and linear to latent_dim
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(prev_ch, latent_dim*2)

    def forward(self, x):
        x = self.res_blocks(x)
        x = self.pool(x).view(x.size(0), -1)
        z = self.fc(x)
        z_mu =z[:, :self.latent_dim]
        z_var = z[:, self.latent_dim:]
        z_var = torch.nn.functional.softplus(z_var)
        z_logvar = torch.log(z_var + 1e-8)
        return z_mu, z_logvar

class ResizeConv2d(nn.Module):
    """ResizeConv2d from Meta's VAE"""
    def __init__(self, in_channels, out_channels, kernel_size=3, scale_factor=2, mode='nearest'):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        
        # Calculate padding to maintain spatial size
        padding = (kernel_size - 1) // 2
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=padding)
    
    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.scale_factor, mode=self.mode)
        x = self.conv(x)
        return x

class ResidualBlockDec(nn.Module):
    def __init__(self, in_channels, out_channels, upsample=True):
        super().__init__()
        
        # conv2 FIRST: in_channels → in_channels (no upsample)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(in_channels)
        
        # conv1 SECOND: in_channels → out_channels (with upsample)
        if upsample:
            self.conv1 = ResizeConv2d(in_channels, out_channels, kernel_size=3, scale_factor=2)
        else:
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        # Shortcut
        if upsample or in_channels != out_channels:
            if upsample:
                self.shortcut = nn.Sequential(
                    ResizeConv2d(in_channels, out_channels, kernel_size=1, scale_factor=2),
                    nn.BatchNorm2d(out_channels)
                )
            else:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1),
                    nn.BatchNorm2d(out_channels)
                )
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x):
        identity = self.shortcut(x)
        
        # Meta's order: conv2 → conv1
        out = F.relu(self.bn2(self.conv2(x)))  # ← conv2 first (in_channels → in_channels)
        out = self.bn1(self.conv1(out))        # ← conv1 second (in_channels → out_channels)
        out += identity
        out = F.relu(out)
        return out
    
class SimpleResNetDecoder(nn.Module):
    def __init__(self,  out_channels=1, latent_dim=64,hidden_channels=[128, 64, 32], fixed_logstd = -1.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.fixed_logstd = fixed_logstd

        self.init_size = 4  # starting spatial size after linear
        self.fc = nn.Linear(latent_dim, hidden_channels[0]*self.init_size*self.init_size)

        layers = []
        prev_ch = hidden_channels[0]
        for ch in hidden_channels[1:]:
            layers.append(ResidualBlockDec(prev_ch, ch))
            prev_ch = ch
        self.decoder = nn.Sequential(*layers)
        self.to_mu = ResizeConv2d(prev_ch, out_channels, kernel_size=3, scale_factor=2)
        self.to_logstd = ResizeConv2d(prev_ch, out_channels, kernel_size=3, scale_factor=2)
    
    def forward(self, z):
        x = self.fc(z).view(z.size(0), -1, self.init_size, self.init_size)
        img_h = self.decoder(x)
        x_mu = self.to_mu(img_h)
        #x_logstd = self.to_logstd(img_h)
        # x_logstd_flat = x_logstd.view(x_logstd.size(0), -1)
        # x_mu_flat = x_mu.view(x_mu.size(0), -1)
        # x_logstd_flat = x_logstd.view(x_logstd.size(0), -1)
        x_logstd = torch.full_like(x_mu, self.fixed_logstd)
        
        return x_mu, x_logstd

class AdaIN(nn.Module):
    def __init__(self, channels, style_dim):
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels, affine=False)
        self.style_scale = nn.Linear(style_dim, channels)
        self.style_shift = nn.Linear(style_dim, channels)

    def forward(self, x, style):
        x_norm = self.norm(x)
        scale = self.style_scale(style).unsqueeze(-1).unsqueeze(-1)
        shift = self.style_shift(style).unsqueeze(-1).unsqueeze(-1)
        return x_norm * scale + shift

class ResBlockAdaIN(nn.Module):
    def __init__(self, in_ch, out_ch, style_dim, upsample=False, noise=True):
        super().__init__()
        self.upsample = upsample
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.adain1 = AdaIN(out_ch, style_dim)
        self.adain2 = AdaIN(out_ch, style_dim)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self.noise = noise
        if upsample:
            self.up = nn.Upsample(scale_factor=2, mode='nearest')
        # optional skip / residual: simple convolution if channels change
        self.skip = nn.Conv2d(in_ch, out_ch, 1, padding=0) if in_ch != out_ch else nn.Identity()

    def forward(self, x, style):
        residual = self.skip(self.up(x)) if self.upsample else self.skip(x)
        out = self.up(x) if self.upsample else x

        out = self.conv1(out)
        out = self.adain1(out, style)
        out = self.lrelu(out)
        if self.noise:
            out = out + torch.randn_like(out) * 0.05  # small per‑pixel noise

        out = self.conv2(out)
        out = self.adain2(out, style)
        out = self.lrelu(out)
        if self.noise:
            out = out + torch.randn_like(out) * 0.05

        return out + residual

class ResNetGenerator(nn.Module):
    def __init__(self, latent_dim=64, out_channels=1, feature_map=64, num_blocks=4, const_size=4):
        super().__init__()
        self.num_blocks = num_blocks
        self.style_dim = latent_dim
        self.const_size = const_size
        # Learnable constant input
        self.constant = nn.Parameter(torch.randn(1, feature_map, const_size, const_size))
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            in_ch = feature_map * (2 ** i)
            out_ch = feature_map * (2 ** (i+1))
            self.blocks.append(ResBlockAdaIN(in_ch, out_ch, latent_dim, upsample=True))

        self.to_image = nn.Sequential(
            nn.Conv2d(out_ch, out_channels, 1),
            nn.Tanh()
        )

    def forward(self, w_list):
        # w_list: list of style vectors, length = num_blocks, each shape [B, style_dim]
        B = w_list[0].size(0)
        x = self.constant.repeat(B, 1, 1, 1)  # [B, feature_map, const_size, const_size]

        for i, block in enumerate(self.blocks):
            x = block(x, w_list[i])

        img = self.to_image(x)
        return img

class ResNetEncoder(nn.Module):
    def __init__(self, latent_dim=64, in_channels=1, feature_map=64, num_blocks=4):
        super().__init__()
        self.blocks = nn.ModuleList()
        out_channels_list = []
        for i in range(num_blocks):
            in_ch  = in_channels if i == 0 else feature_map * (2 ** i)
            out_ch = feature_map * (2 ** (i+1))
            self.blocks.append(nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1),
                nn.LeakyReLU(0.2)
            ))
            out_channels_list.append(out_ch)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.num_blocks = num_blocks
        self.style_dim = latent_dim

        self.to_style = nn.ModuleList([
            nn.Linear(out_channels_list[i], latent_dim)
            for i in range(num_blocks)
        ])

    def forward(self, x):
        w_list = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            pooled = self.global_pool(x).view(x.size(0), -1)
            w = self.to_style[i](pooled)
            w_list.append(w)
        return w_list
