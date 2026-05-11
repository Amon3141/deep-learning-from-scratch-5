import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from torchvision import datasets, transforms

class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.linear_mu = nn.Linear(hidden_dim, latent_dim)
        self.linear_logvar = nn.Linear(hidden_dim, latent_dim)
    
    def forward(self, x):
        h = self.linear(x)
        h = F.relu(h)
        mu = self.linear_mu(h)
        logvar = self.linear_logvar(h) # logvar is used in the loss function
        sigma = torch.exp(0.5 * logvar)
        return mu, sigma

class Decoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim, output_dim):
        super().__init__()
        self.linear1 = nn.Linear(latent_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, z):
        h = self.linear1(z)
        h = F.relu(h)
        h = self.linear2(h)
        x_hat = F.sigmoid(h) # MNIST data pixels are in [0,1]
        return x_hat

# introduce random number eps to allow backward propagation of "sampling"
def reparameterize(mu, sigma):
    eps = torch.randn_like(sigma)
    z = mu + eps * sigma
    return z

class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.endoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_dim, input_dim)
    
    def get_loss(self, x):
        mu, sigma = self.encoder(x)
        z = reparameterize(mu, sigma)
        x_hat = self.decoder(z)
        
        # Loss function: L = L1 - L2 where:
        #  L1 (reconstruction term) = sum_{d=1}^D (x_d - {x_hat}_d)^2 | D = dim(x)
        #  L2 (regularization term) = sum_{h=1}^H (1 + log({sigma_h}^2) - {mu_h}^2 - {sigma_h}^2) | H = dim(z)
        L1 = F.mse_loss(x_hat, x, reduction='sum')
        L2 = torch.sum(1 + torch.log(sigma ** 2) - mu ** 2 - sigma ** 2)
        
        batch_size = len(x)
        return (L1 - L2) / batch_size