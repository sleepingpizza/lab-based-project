# schedule.py — replace the entire file with this

import math
import torch

def get_schedule(schedule_type: str, T: int, beta_start=1e-4,
                 beta_end=0.02, device="cpu"):

    if schedule_type == "linear":
        betas = torch.linspace(beta_start, beta_end, T, device=device)

    elif schedule_type == "cosine":
        steps = torch.arange(T + 1, dtype=torch.float64)
        s = 0.008
        f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bar = f / f[0]
        betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
        betas = torch.clamp(betas, 1e-4, 0.9999).float().to(device)

    else:
        raise ValueError(f"Unknown schedule: {schedule_type}")

    alphas    = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)

    sqrt_alpha_bar           = torch.sqrt(alpha_bar)
    sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)
    sqrt_recip_alpha         = torch.sqrt(1.0 / alphas)

    alpha_bar_prev     = torch.cat([torch.ones(1, device=device), alpha_bar[:-1]])
    posterior_variance = (betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)).clamp(min=1e-20)

    return (betas, alpha_bar, sqrt_alpha_bar,
            sqrt_one_minus_alpha_bar, sqrt_recip_alpha, posterior_variance)