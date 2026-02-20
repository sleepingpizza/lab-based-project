import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
T        = 1000
β_start  = 1e-4   
β_end    = 0.02

betas    = torch.linspace(β_start, β_end, T, device=device)       
alphas   = 1.0 - betas                                              
alpha_bar = torch.cumprod(alphas, dim=0)                            

sqrt_alpha_bar       = torch.sqrt(alpha_bar)                         
sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)            

print("\n" + "=" * 50)
print("NOISE SCHEDULE — key values")
print("=" * 50)
for t_check in [0, 99, 499, 999]:
    print(f"  t={t_check+1:>4d} | β={betas[t_check]:.5f} | "
          f"ᾱ={alpha_bar[t_check]:.6f} | "
          f"√ᾱ={sqrt_alpha_bar[t_check]:.4f} | "
          f"√(1-ᾱ)={sqrt_one_minus_alpha_bar[t_check]:.4f}")

assert alpha_bar[-1].item() < 1e-3, \
    "ᾱ_T is not close enough to 0 — schedule may be too short!"
print(f"\n  ✓ ᾱ_T = {alpha_bar[-1].item():.2e}  (effectively 0 — schedule is valid)")


def q_sample(x_0: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    
    sqrt_ab     = sqrt_alpha_bar[t].view(-1, 1, 1)
    sqrt_one_ab = sqrt_one_minus_alpha_bar[t].view(-1, 1, 1)

    eps  = torch.randn_like(x_0)                    
    x_t  = sqrt_ab * x_0  +  sqrt_one_ab * eps    

    return x_t, eps


def sample_timesteps(batch_size: int) -> torch.Tensor:
    
    return torch.randint(0, T, (batch_size,), device=device)


print("\n" + "=" * 50)
print("LOADING DATA")
print("=" * 50)

X_train = np.load("X_train.npy")                         
print(f"  X_train shape : {X_train.shape}")
print(f"  Value range   : [{X_train.min():.4f}, {X_train.max():.4f}]")

SAMPLE_IDX = 500
x0_np  = X_train[SAMPLE_IDX]                              
x0     = torch.tensor(x0_np, dtype=torch.float32,
                      device=device).unsqueeze(0).unsqueeze(0)

print(f"  Using sample index : {SAMPLE_IDX}")
print(f"  x_0 tensor shape   : {x0.shape}  (B=1, C=1, L=24)")


timesteps_to_plot = [0, 100, 500, 999]   
t_labels          = [1,  100, 500, 1000] 

noised_signals = []
snr_values     = []

for t_idx in timesteps_to_plot:
    t_tensor = torch.tensor([t_idx], device=device)

    if t_idx == 0:
        noised_signals.append(x0_np.copy())
        snr = float('inf')
    else:
        x_t, eps = q_sample(x0, t_tensor)
        noised_signals.append(x_t.squeeze().cpu().numpy())

        ab = alpha_bar[t_idx].item()
        snr = 10 * np.log10(ab / (1 - ab + 1e-10))

    snr_values.append(snr)

fig = plt.figure(figsize=(16, 12))
fig.suptitle(
    "PJME Forward Diffusion Process\n"
    r"$x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon$",
    fontsize=14, fontweight="bold", y=0.98
)

gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35)

hours = np.arange(24)
colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]

ax_waves = [fig.add_subplot(gs[0, i]) for i in range(4)]

for ax, signal, t_label, t_idx, color, snr in zip(
        ax_waves, noised_signals, t_labels, timesteps_to_plot, colors, snr_values):

    ax.plot(hours, signal, color=color, lw=1.8)
    ax.fill_between(hours, signal, alpha=0.15, color=color)

    snr_str = f"{snr:.1f} dB" if np.isfinite(snr) else "∞ dB"
    ax.set_title(f"t = {t_label}\nSNR ≈ {snr_str}", fontsize=10, fontweight="bold")
    ax.set_ylim(-0.3, 1.3)
    ax.set_xlabel("Hour", fontsize=8)
    ax.set_ylabel("Scaled Load" if t_label == 1 else "", fontsize=8)
    ax.axhline(0, color="gray", lw=0.5, linestyle=":")
    ax.axhline(1, color="gray", lw=0.5, linestyle=":")
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=7)

 
    if t_label > 1:
        ax.plot(hours, x0_np, color="black", lw=0.8, alpha=0.25,
                linestyle="--", label="x₀ reference")
        ax.legend(fontsize=6, loc="upper right")


ax_ab = fig.add_subplot(gs[1, :2])
t_range = np.arange(1, T + 1)
ab_np   = alpha_bar.cpu().numpy()

ax_ab.plot(t_range, ab_np, color="#3F51B5", lw=2)
ax_ab.set_title(r"$\bar{\alpha}_t$ — Cumulative Signal Retention", fontsize=10, fontweight="bold")
ax_ab.set_xlabel("Timestep t")
ax_ab.set_ylabel(r"$\bar{\alpha}_t$")
ax_ab.grid(alpha=0.3)

for t_idx, t_label, color in zip(timesteps_to_plot[1:], t_labels[1:], colors[1:]):
    ax_ab.scatter(t_label, ab_np[t_idx], color=color, zorder=5, s=60)
    ax_ab.annotate(f"t={t_label}\n({ab_np[t_idx]:.4f})",
                   xy=(t_label, ab_np[t_idx]),
                   xytext=(t_label + 40, ab_np[t_idx] + 0.05),
                   fontsize=7, color=color,
                   arrowprops=dict(arrowstyle="->", color=color, lw=0.8))

ax_beta = fig.add_subplot(gs[1, 2:])
betas_np = betas.cpu().numpy()
ax_beta.plot(t_range, betas_np, color="#9C27B0", lw=2)
ax_beta.set_title(r"$\beta_t$ — Linear Noise Schedule", fontsize=10, fontweight="bold")
ax_beta.set_xlabel("Timestep t")
ax_beta.set_ylabel(r"$\beta_t$")
ax_beta.grid(alpha=0.3)

ax_hist = fig.add_subplot(gs[2, :2])
final_signal = noised_signals[-1]
ax_hist.hist(final_signal, bins=12, color="#F44336", edgecolor="white",
             lw=0.5, density=True, alpha=0.7, label=r"$x_{1000}$ distribution")

x_ref = np.linspace(-3, 3, 200)
gauss = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x_ref ** 2)
ax_hist.plot(x_ref, gauss, "k--", lw=1.5, label=r"$\mathcal{N}(0,1)$")
ax_hist.set_title("t=1000 Distribution vs N(0,1)\n(should match if schedule is valid)",
                  fontsize=10, fontweight="bold")
ax_hist.set_xlabel("Value")
ax_hist.set_ylabel("Density")
ax_hist.legend(fontsize=8)
ax_hist.grid(alpha=0.3)

ax_snr = fig.add_subplot(gs[2, 2:])
finite_t   = t_range
snr_curve  = 10 * np.log10(ab_np / (1 - ab_np + 1e-10))
ax_snr.plot(finite_t, snr_curve, color="#009688", lw=2)
ax_snr.axhline(0, color="red", lw=1, linestyle="--", label="SNR = 0 dB (signal = noise)")
ax_snr.set_title("Signal-to-Noise Ratio (dB) vs Timestep", fontsize=10, fontweight="bold")
ax_snr.set_xlabel("Timestep t")
ax_snr.set_ylabel("SNR (dB)")
ax_snr.legend(fontsize=8)
ax_snr.grid(alpha=0.3)

for t_idx, t_label, color in zip(timesteps_to_plot[1:], t_labels[1:], colors[1:]):
    snr_val = 10 * np.log10(ab_np[t_idx] / (1 - ab_np[t_idx] + 1e-10))
    ax_snr.scatter(t_label, snr_val, color=color, zorder=5, s=60)

plt.savefig("forward_diffusion_demo.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n  Plot saved: forward_diffusion_demo.png")


print("\n" + "=" * 50)
print("FORWARD PROCESS COMPLETE — Summary")
print("=" * 50)
print(f"  T (total steps)     : {T}")
print(f"  β range             : {β_start} → {β_end}")
print(f"  ᾱ at t=1            : {alpha_bar[0].item():.6f}")
print(f"  ᾱ at t=100          : {alpha_bar[99].item():.6f}")
print(f"  ᾱ at t=500          : {alpha_bar[499].item():.6f}")
print(f"  ᾱ at t=1000         : {alpha_bar[999].item():.2e}")
print(f"\n  ✓ Schedule confirmed valid  (ᾱ_T ≈ 0)")
