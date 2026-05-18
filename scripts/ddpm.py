import torch
from torch import nn

"""
DDPM (Denoising Diffusion Probabilistic Model)
"""

# We implement the version where NN predicts the noise (ε ~ N(0, I))

# Sinusoidal positional encoding
#   encodes an integer (position) -> vector
#   proposed in "Attention is All You Need"

def _pos_encoding(t, output_dim, device='cpu'):
    D = output_dim
    v = torch.zeros(D, device=device)
    
    i = torch.arange(0, D, device=device)
    div_term = 10000 ** (i / D)
    
    v[0::2] = torch.sin(t / div_term[0::2])
    v[1::2] = torch.cos(t / div_term[1::2])
    return v

def pos_encoding(ts, output_dim, device='cpu'):
    batch_size = len(ts)
    v = torch.zeros(batch_size, output_dim, device=device)
    for i in range(batch_size):
        v[i] = _pos_encoding(ts[i], output_dim, device)
    return v

# Neural network for DDPM (UNet)
#   We use this NN to get ε_θ(x_t, t) := NN(x_t, t)
#   ε_θ is used to predict the posterior p_θ(x_{t-1} | x_0, x_t)

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_embed_dim):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU()
        )
        self.mlp = nn.Sequential(
            nn.Linear(time_embed_dim, in_ch),
            nn.ReLU(),
            nn.Linear(in_ch, in_ch)
        )
        
    def forward(self, x, v):
        N, C, _, _ = x.shape
        v = self.mlp(v)        # v: (N,D) -> (N,C)
        v = v.view(N, C, 1, 1) # rehape for the broadcast to work (1,1) -> (H,W)
        y = self.convs(x + v)
        return y

class UNet(nn.Module):
    def __init__(self, in_ch=1, time_embed_dim=100, num_labels=None):
        super().__init__()
        self.time_embed_dim = time_embed_dim
        
        self.down1 = ConvBlock(in_ch, 64, time_embed_dim)
        self.down2 = ConvBlock(64, 128, time_embed_dim)
        self.bot1 = ConvBlock(128, 256, time_embed_dim)
        self.up2 = ConvBlock(128 + 256, 128, time_embed_dim)
        self.up1 = ConvBlock(64 + 128, 64, time_embed_dim)
        self.out = nn.Conv2d(64, in_ch, 1)
        
        self.maxpool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear')
        
        if num_labels is not None:
            self.label_emb = nn.Embedding(num_labels, time_embed_dim)
    
    def forward(self, x, timesteps, labels=None):
        v = pos_encoding(timesteps, self.time_embed_dim, x.device)
        
        if labels is not None and hasattr(self, "label_emb"):
            v += self.label_emb(labels)
        
        x1 = self.down1(x, v)
        x = self.maxpool(x1)
        x2 = self.down2(x, v)
        x = self.maxpool(x2)
        
        x = self.bot1(x, v)
        
        x = self.upsample(x)
        x = torch.cat([x, x2], dim=1)
        x = self.up2(x, v)
        x = self.upsample(x)
        x = torch.cat([x, x1], dim=1)
        x = self.up1(x, v)
        x = self.out(x)
        return x

# Diffusion process
#   q(x_t | x_{t-1}) = N(x_t; sqrt(1 - β_t)x_{t-1}, β_tI)
#   We can use reparameterization trick to sample ε instead:
#     ε ~ N(0, I)
#     x_t = sqrt(1 - β_t)x_{t-1} + sqrt(β_t)ε

# Because
#   1. each diffusion step is linear Gaussian transition
#   2. we assume Markov property (t-1 -> t) in the diffusion process
# we can write q(x_t | x_0) for an arbitrary t in a closed Gaussian form:
#   q(x_t | x_0) = N(x_t; sqrt(α_t^{bar})x_{t-1}, (1 - α_t^{bar})I)
#   where α_t^{bar} = {α_t}{α_{t-1}}...{α_0}, α_t = 1 - β_t

# CFG (Classifier-Free Guidance)
#   In reality, we often want to predict p(x | y) where y is condition
#   We can do so by using the following expansion:
#     log p(x | y) = log p(x) + log p(y | x) - log p(y)
#                  = log p(x) + log p(y | x)
#   Since, in DDPM, the score function ∇_x log p(x) is constant times the noise ε,
#   it is mathematically equivalent to predict the noise and score in DDPM.
#   Thus, we can add a noise ε ~= ∇_x log p(x | y) in the denoising process to achieve
#   the conditional diffusion model.
#   In practice, we want to control the contribution of the classifier term log p(y | x)
#   by a multiplier γ, so we will use
#     ∇_x log p(x | y) ~= ∇_x log p(x) + γ(∇_x log p(y | x))
#                       = ∇_x log p(x) + γ(∇_x log p(x | y) - ∇_x log p(x))
#   Here, we can use a single neural network NN_θ to obtain:
#     unconditional noise: s_θ(x, t, ∅) = ε_uncond ~= ∇_x log p(x)
#       conditional noise: s_θ(x, t, y) = ε_cond   ~= ∇_x log p(x | y)
#   and calculate the noise ε we apply by: ε_uncond + γ(ε_cond - ε_uncond)
#
#   Applying CFG produces better results because it balances image naturalness
#   (via ε_uncond) with condition conformance (via ε_cond).

class Diffuser:
    def __init__(self, num_timesteps=1000, beta_start=0.0001, beta_end=0.02, device='cpu'):
        self.num_timesteps = num_timesteps
        self.device = device
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
    
    def add_noise(self, x_0, t):
        T = self.num_timesteps
        assert (1 <= t).all() and (t <= T).all()
        t_idx = t - 1
        
        alpha_bar = self.alpha_bars[t_idx]
        N = alpha_bar.size(0)
        alpha_bar = alpha_bar.view(N, 1, 1, 1)
        
        noise = torch.randn_like(x_0, device=self.device)
        x_t = torch.sqrt(alpha_bar) * x_0 + torch.sqrt(1 - alpha_bar) * noise
        return x_t, noise
    
    def denoise(self, model, x, t, labels, gamma):
        T = self.num_timesteps
        assert (1 <= t).all() and (t <= T).all()
        t_idx = t - 1
        
        alpha = self.alphas[t_idx]
        alpha_bar = self.alpha_bars[t_idx]
        alpha_bar_prev = self.alpha_bars[t_idx-1]
        
        N = alpha_bar.size(0)
        alpha = alpha.view(N, 1, 1, 1)
        alpha_bar = alpha_bar.view(N, 1, 1, 1)
        alpha_bar_prev = alpha_bar_prev.view(N, 1, 1, 1)
        
        model.eval()
        with torch.no_grad():
            eps_uncond = model(x, t)
            eps_cond = model(x, t, labels)
            eps = eps_uncond + gamma * (eps_cond - eps_uncond)
        model.train()
        
        noise = torch.randn_like(x, device=self.device) # noise.shape = (N, C, H, W)
        noise[t == 1] = 0
        
        mu = (x - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * eps) / torch.sqrt(alpha)
        std = torch.sqrt((1 - alpha) * (1 - alpha_bar_prev) / (1 - alpha_bar))
        return mu + std * noise