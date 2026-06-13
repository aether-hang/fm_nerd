import torch
import torch.nn as nn
import numpy as np


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half_dim = self.dim // 2
        emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) *
                        (-np.log(10000) / (half_dim - 1)))
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class DenoiserMLP(nn.Module):
    def __init__(self, code_dim, hidden_dims=[256, 256, 256], time_dim=128):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )

        layers = []
        in_dim = code_dim + time_dim
        for hd in hidden_dims:
            layers.append(nn.Linear(in_dim, hd))
            layers.append(nn.SiLU())
            in_dim = hd
        layers.append(nn.Linear(in_dim, code_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        h = torch.cat([x, t_emb], dim=-1)
        return self.net(h)


class LatentDiffusionModel(nn.Module):
    def __init__(self, code_dim, hidden_dims=[256, 256, 256], num_timesteps=1000,
                 beta_start=1e-4, beta_end=0.02):
        super().__init__()
        self.code_dim = code_dim
        self.num_timesteps = num_timesteps
        self.denoiser = DenoiserMLP(code_dim, hidden_dims)

        betas = torch.linspace(beta_start, beta_end, num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]])

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))

    def noise_code(self, x0, t):
        noise = torch.randn_like(x0)
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        xt = sqrt_alpha * x0 + sqrt_one_minus_alpha * noise
        return xt, noise

    def denoise(self, xt, t):
        return self.denoiser(xt, t)

    def denoising_loss(self, x0):
        B = x0.shape[0]
        t = torch.randint(0, self.num_timesteps, (B,), device=x0.device)
        xt, noise = self.noise_code(x0, t)
        pred_noise = self.denoise(xt, t.float() / self.num_timesteps)
        return nn.functional.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample(self, batch_size, device, num_inference_steps=None):
        if num_inference_steps is None:
            num_inference_steps = self.num_timesteps

        x = torch.randn(batch_size, self.code_dim, device=device)
        timesteps = torch.linspace(self.num_timesteps - 1, 0, num_inference_steps,
                                   dtype=torch.long, device=device)

        for t in timesteps:
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.float32) / self.num_timesteps
            pred_noise = self.denoise(x, t_batch)

            alpha = self.alphas[t].view(-1, 1)
            alpha_cumprod = self.alphas_cumprod[t].view(-1, 1)
            beta = self.betas[t].view(-1, 1)

            if t > 0:
                noise = torch.randn_like(x)
            else:
                noise = 0

            x = (x - (beta / torch.sqrt(1 - alpha_cumprod)) * pred_noise) / torch.sqrt(alpha)
            x = x + torch.sqrt(beta) * noise

        return x

    @torch.no_grad()
    def sample_with_gradient_guidance(self, batch_size, device, guidance_fn, guidance_scale=0.1,
                                      num_inference_steps=50):
        x = torch.randn(batch_size, self.code_dim, device=device)
        timesteps = torch.linspace(self.num_timesteps - 1, 0, num_inference_steps,
                                   dtype=torch.long, device=device)

        for t in timesteps:
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.float32) / self.num_timesteps
            x.requires_grad_(True)
            pred_noise = self.denoise(x, t_batch)

            alpha = self.alphas[t].view(-1, 1)
            alpha_cumprod = self.alphas_cumprod[t].view(-1, 1)
            beta = self.betas[t].view(-1, 1)

            if guidance_fn is not None:
                guidance_loss = guidance_fn(x)
                grad = torch.autograd.grad(guidance_loss, x)[0]
                pred_noise = pred_noise - guidance_scale * grad

            x = x.detach()
            if t > 0:
                noise = torch.randn_like(x)
            else:
                noise = 0

            x = (x - (beta / torch.sqrt(1 - alpha_cumprod)) * pred_noise) / torch.sqrt(alpha)
            x = x + torch.sqrt(beta) * noise

        return x
