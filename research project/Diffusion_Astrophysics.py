import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving files
import matplotlib.pyplot as plt

# ----------------------------
# Simulated astrophysics problem:
# 1D stellar spectrum denoising (instrument noise)
# x: clean spectrum (latent)
# y: observed noisy spectrum (condition)
# Goal: sample x ~ p(x | y) using a diffusion prior + likelihood guidance
# ----------------------------

torch.manual_seed(0)
np.random.seed(0)
device = torch.device("cpu")

L = 128  # spectrum length (kept small for CPU)
T = 200  # diffusion steps (small enough for CPU demo)

# ----- Simulate clean spectra: absorption lines + continuum slope -----
def make_spectrum_batch(n: int, L: int = L) -> torch.Tensor:
    x = torch.linspace(0, 1, L).unsqueeze(0).repeat(n, 1)  # (n, L)
    spec = torch.ones(n, L)

    # continuum tilt
    tilt = torch.empty(n, 1).uniform_(-0.2, 0.2)
    spec = spec * (1.0 + tilt * (x - 0.5))

    # add absorption lines (Gaussian dips)
    n_lines = torch.randint(low=2, high=5, size=(n,))
    for i in range(n):
        for _ in range(int(n_lines[i].item())):
            c = float(torch.empty(1).uniform_(0.1, 0.9))   # center
            w = float(torch.empty(1).uniform_(0.01, 0.05)) # width
            a = float(torch.empty(1).uniform_(0.1, 0.6))   # depth
            spec[i] = spec[i] - a * torch.exp(-0.5 * ((x[i] - c) / w) ** 2)

    # small smooth variations
    spec = spec + 0.01 * torch.randn_like(spec)
    return spec.clamp(0.0, 1.2)

# ----- DDPM schedule -----
betas = torch.linspace(1e-4, 2e-2, T, device=device)
alphas = 1.0 - betas
abar = torch.cumprod(alphas, dim=0)
abar_prev = torch.cat([torch.ones(1, device=device), abar[:-1]], dim=0)

sqrt_abar = torch.sqrt(abar)
sqrt_1m_abar = torch.sqrt(1.0 - abar)
post_var = betas * (1.0 - abar_prev) / (1.0 - abar)

# ----- Sinusoidal time embedding -----
def t_embed(t: torch.Tensor, dim: int = 64) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=t.device) / (half - 1))
    tt = (t.float() / (T - 1)).unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(tt), torch.cos(tt)], dim=1)
    return emb

# ----- Tiny MLP noise predictor eps_theta(x_t, t) -----
class NoiseNet(nn.Module):
    def __init__(self, L: int, tdim: int = 64, hidden: int = 256):
        super().__init__()
        self.tdim = tdim
        self.net = nn.Sequential(
            nn.Linear(L + tdim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, L),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = t_embed(t, self.tdim)
        return self.net(torch.cat([x_t, emb], dim=1))

model = NoiseNet(L).to(device)
opt = torch.optim.Adam(model.parameters(), lr=2e-3)

# ----- Train diffusion prior on clean spectra (unconditional) -----
steps = 1500
batch = 128

model.train()
for step in range(steps):
    x0 = make_spectrum_batch(batch).to(device)
    t = torch.randint(0, T, (batch,), device=device)
    eps = torch.randn_like(x0)

    s1 = sqrt_abar[t].unsqueeze(1)
    s2 = sqrt_1m_abar[t].unsqueeze(1)
    x_t = s1 * x0 + s2 * eps

    eps_pred = model(x_t, t)
    loss = torch.mean((eps_pred - eps) ** 2)

    opt.zero_grad()
    loss.backward()
    opt.step()

    if (step + 1) % 300 == 0:
        print(f"train step {step+1:4d}/{steps} | loss {loss.item():.4f}")

# ----- Create one observed noisy spectrum y (inverse problem instance) -----
x_true = make_spectrum_batch(1).to(device)  # (1,L)
sigma_obs = 0.08
y_obs = (x_true + sigma_obs * torch.randn_like(x_true)).to(device)

# ----- Posterior sampling with simple likelihood guidance -----
@torch.no_grad()
def posterior_sample(y: torch.Tensor, n: int = 32, guidance: float = 1.0) -> torch.Tensor:
    """
    Likelihood: y = x + N(0, sigma_obs^2 I)
    Guidance uses grad log p(y|x) ~ (y - x)/sigma^2 (plugged in as a heuristic correction).
    """
    model.eval()
    y = y.repeat(n, 1)

    x = torch.randn(n, L, device=device)  # start from noise
    for ti in reversed(range(T)):
        t = torch.full((n,), ti, device=device, dtype=torch.long)
        eps_pred = model(x, t)

        alpha_t = alphas[ti]
        beta_t = betas[ti]
        abar_t = abar[ti]

        # Standard DDPM mean
        mean = (1.0 / torch.sqrt(alpha_t)) * (x - (beta_t / torch.sqrt(1.0 - abar_t)) * eps_pred)

        # Likelihood guidance: push toward y
        mean = mean + guidance * beta_t * (y - mean) / (sigma_obs ** 2)

        if ti > 0:
            x = mean + torch.sqrt(post_var[ti]) * torch.randn_like(x)
        else:
            x = mean
    return x.cpu()

samples = posterior_sample(y_obs, n=64, guidance=0.6).numpy()
x_true_np = x_true.cpu().numpy().flatten()
y_obs_np = y_obs.cpu().numpy().flatten()

post_mean = samples.mean(axis=0)
post_std = samples.std(axis=0)

# ----- Plot results -----
plt.figure(figsize=(9, 4))
xx = np.arange(L)
plt.plot(xx, x_true_np, linewidth=2, label="True latent spectrum x")
plt.plot(xx, y_obs_np, linewidth=1, label="Observed spectrum y (noisy)")
plt.plot(xx, post_mean, linewidth=2, label="Posterior mean (diffusion samples)")
plt.fill_between(xx, post_mean - 2 * post_std, post_mean + 2 * post_std, alpha=0.2,
                 label="Approx. 95% band (±2 std)")
plt.ylim(0, 1.25)
plt.xlabel("Wavelength bin")
plt.ylabel("Flux (normalized)")
plt.title("CPU toy experiment: conditional diffusion posterior sampling for spectrum denoising")
plt.legend(loc="lower left")
plt.tight_layout()

# ----- Save plot to a valid path on any OS -----
out_dir = Path.cwd() / "outputs"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "astro_diffusion_spectrum_posterior.png"

plt.savefig(out_path, dpi=200)
print(f"Saved figure to: {out_path.resolve()}")
