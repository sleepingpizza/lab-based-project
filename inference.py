"""
DDPM Inference & Evaluation — PJME 24-hour Load Sequences
==========================================================
Loads the trained UNet1D, runs the full DDPM reverse process to generate
synthetic 24-hour load profiles, denormalises them to MW, and evaluates
against the test set.

IMPORTANT — on MAE/RMSE framing:
  Generated samples are SYNTHETIC, not paired with test samples.
  Point-to-point MAE(generated[i], test[i]) is meaningless.
  We instead compute:
    1. Mean-profile MAE/RMSE  : mean of generated vs mean of test
    2. Distributional stats   : mean, std, min, max across both sets
  These are the correct metrics for generative model evaluation.

Prerequisites:
    unet1d.py               — model definition
    checkpoints/best_model.pt — trained weights
    X_test.npy              — (N, 24) normalised test windows
    scaler_pjme.pkl         — fitted MinMaxScaler (from preprocessing)
"""

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error

from unet import UNet1D

# ─────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────
CKPT_PATH    = "checkpoints/best_model.pt"
SCALER_PATH  = "scaler_pjme.pkl"
N_GENERATE   = 1000      # total synthetic samples to generate
N_PLOT       = 5         # profiles to show in visualisation
BATCH_SIZE   = 128       # reverse diffusion batch size (GPU memory dependent)

# Diffusion schedule — must match training exactly
T          = 1000
BETA_START = 1e-4
BETA_END   = 0.02

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device : {device}\n")


# ─────────────────────────────────────────────
# 1. REBUILD NOISE SCHEDULE
# ─────────────────────────────────────────────
betas     = torch.linspace(BETA_START, BETA_END, T, device=device)
alphas    = 1.0 - betas
alpha_bar = torch.cumprod(alphas, dim=0)

sqrt_recip_alpha          = torch.sqrt(1.0 / alphas)
sqrt_one_minus_alpha_bar  = torch.sqrt(1.0 - alpha_bar)

# Posterior variance σ_t² = β_t  (simplest choice, used in original DDPM)
# Some implementations use the "lower bound" variance; β_t is safe and standard.
posterior_variance = betas.clone()


# ─────────────────────────────────────────────
# 2. LOAD MODEL
# ─────────────────────────────────────────────
print("Loading model...")
model = UNet1D(in_channels=1, init_ch=64, time_emb_dim=256).to(device)

ckpt = torch.load(CKPT_PATH, map_location=device)
model.load_state_dict(ckpt["model_state"])
model.eval()

trained_epoch  = ckpt.get("epoch", "?")
best_val_loss  = ckpt.get("val_loss", "?")
print(f"  Loaded checkpoint : epoch {trained_epoch}, val_loss = {best_val_loss:.6f}")
print(f"  Parameters        : {sum(p.numel() for p in model.parameters()):,}\n")


# ─────────────────────────────────────────────
# 3. LOAD SCALER & TEST DATA
# ─────────────────────────────────────────────
scaler = joblib.load(SCALER_PATH)
print(f"Scaler loaded from : {SCALER_PATH}")
print(f"  Fitted range : [{scaler.data_min_[0]:.1f}, {scaler.data_max_[0]:.1f}] MW\n")

X_test_norm = np.load("X_test.npy")     # (N, 24), values in [0,1]
print(f"Test set loaded : {X_test_norm.shape}")

# Denormalise test set to MW for evaluation
def denorm(x_scaled: np.ndarray) -> np.ndarray:
    """
    Inverse MinMax transform.
    x_scaled : (N, 24) or (24,) — values in [0,1]
    returns  : same shape — values in MW
    """
    flat   = x_scaled.reshape(-1, 1)
    mw     = scaler.inverse_transform(flat)
    return mw.reshape(x_scaled.shape)

X_test_mw = denorm(X_test_norm)         # (N, 24) in MW
print(f"Test set MW range : [{X_test_mw.min():.0f}, {X_test_mw.max():.0f}] MW\n")


# ─────────────────────────────────────────────
# 4. DDPM REVERSE PROCESS  (sampling)
# ─────────────────────────────────────────────
"""
DDPM Reverse Step (Algorithm 2 from Ho et al. 2020):

  x_{t-1} = (1/√α_t) * [ x_t - (β_t / √(1-ᾱ_t)) * ε̂_θ(x_t, t) ]
            + σ_t * z,    z ~ N(0,I) if t > 1 else z = 0

Where:
  ε̂_θ(x_t, t) = model prediction of the noise added at step t
  σ_t          = √β_t  (posterior standard deviation)
  The z=0 at t=1 ensures the final step is deterministic (no extra noise).
"""

@torch.no_grad()
def ddpm_sample(model: torch.nn.Module,
                n_samples: int,
                seq_len: int = 24) -> torch.Tensor:
    """
    Generate n_samples synthetic sequences via full DDPM reverse process.

    Args:
        model     : trained UNet1D
        n_samples : number of sequences to generate
        seq_len   : length of each sequence (24 for hourly day)

    Returns:
        x_0 : (n_samples, 1, 24) tensor, values approximately in [0,1]
    """
    print(f"Running reverse diffusion for {n_samples} samples...")
    print(f"  T = {T} steps  |  batch size = {BATCH_SIZE}")

    all_samples = []

    # Process in batches to respect GPU memory
    for batch_start in range(0, n_samples, BATCH_SIZE):
        batch_n = min(BATCH_SIZE, n_samples - batch_start)

        # Step 1: Start from pure Gaussian noise x_T ~ N(0, I)
        x = torch.randn(batch_n, 1, seq_len, device=device)

        # Step 2: Iteratively denoise from t=T down to t=1
        for t_idx in reversed(range(T)):
            t_tensor = torch.full((batch_n,), t_idx,
                                  dtype=torch.long, device=device)

            # Predict the noise ε̂_θ(x_t, t)
            eps_pred = model(x, t_tensor)

            # Extract per-step schedule values
            beta_t         = betas[t_idx]
            sqrt_recip_a_t = sqrt_recip_alpha[t_idx]
            sqrt_1m_ab_t   = sqrt_one_minus_alpha_bar[t_idx]

            # Compute the denoised mean (no stochastic term yet)
            # x_{t-1} mean = (1/√α_t) * (x_t - β_t/√(1-ᾱ_t) * ε̂)
            model_mean = sqrt_recip_a_t * (
                x - (beta_t / sqrt_1m_ab_t) * eps_pred
            )

            # Add stochastic noise term for t > 0 (Langevin dynamics)
            # At t=0, no noise is added — the final step is deterministic
            if t_idx > 0:
                noise  = torch.randn_like(x)
                sigma_t = torch.sqrt(posterior_variance[t_idx])
                x = model_mean + sigma_t * noise
            else:
                x = model_mean

        all_samples.append(x.cpu())

        pct = min(batch_start + BATCH_SIZE, n_samples) / n_samples * 100
        print(f"  Generated {min(batch_start + BATCH_SIZE, n_samples)}"
              f"/{n_samples} samples  ({pct:.0f}%)", end="\r")

    print()  # newline after progress
    return torch.cat(all_samples, dim=0)    # (N, 1, 24)


# ── Generate samples ──────────────────────────
generated_norm = ddpm_sample(model, N_GENERATE)          # (N, 1, 24) in ~[0,1]
generated_norm_np = generated_norm.squeeze(1).numpy()    # (N, 24)

print(f"\nGenerated samples shape : {generated_norm_np.shape}")
print(f"Generated value range   : [{generated_norm_np.min():.3f}, "
      f"{generated_norm_np.max():.3f}]  (normalised)")

# Clamp to [0,1] before inverse transform
# Values slightly outside this range are expected (Gaussian tails) and safe to clamp
generated_norm_clamped = np.clip(generated_norm_np, 0.0, 1.0)
generated_mw = denorm(generated_norm_clamped)            # (N, 24) in MW

print(f"Generated MW range      : [{generated_mw.min():.0f}, "
      f"{generated_mw.max():.0f}] MW\n")


# ─────────────────────────────────────────────
# 5. METRICS
# ─────────────────────────────────────────────
"""
Correct evaluation strategy for generative models:

  Mean-profile comparison:
    Compute the hourly mean across all N generated samples → (24,)
    Compute the hourly mean across all test samples        → (24,)
    MAE/RMSE between these two mean curves.
    This measures whether the model captures the CORRECT SHAPE of a typical day.

  Distributional statistics:
    Compare per-hour mean, std, min, max between generated and test sets.
    This measures whether the model captures the CORRECT RANGE of values.
"""

print("=" * 55)
print("EVALUATION METRICS")
print("=" * 55)

# ── Mean profile comparison (in MW) ──────────
mean_generated = generated_mw.mean(axis=0)    # (24,) mean hourly profile
mean_test      = X_test_mw.mean(axis=0)       # (24,)

profile_mae  = mean_absolute_error(mean_test, mean_generated)
profile_rmse = np.sqrt(mean_squared_error(mean_test, mean_generated))

print("\n  Mean-Profile Comparison (Generated vs Test):")
print(f"    MAE  : {profile_mae:.2f} MW")
print(f"    RMSE : {profile_rmse:.2f} MW")
print(f"    (As % of mean test load: "
      f"{100*profile_mae/mean_test.mean():.2f}% MAE, "
      f"{100*profile_rmse/mean_test.mean():.2f}% RMSE)")

# ── Distributional statistics ─────────────────
print("\n  Distributional Statistics (full sets):")
stats = {
    "Mean (MW)"  : (generated_mw.mean(),       X_test_mw.mean()),
    "Std  (MW)"  : (generated_mw.std(),         X_test_mw.std()),
    "Min  (MW)"  : (generated_mw.min(),         X_test_mw.min()),
    "Max  (MW)"  : (generated_mw.max(),         X_test_mw.max()),
    "Peak hour"  : (mean_generated.argmax(),     mean_test.argmax()),
    "Trough hour": (mean_generated.argmin(),     mean_test.argmin()),
}
print(f"    {'Metric':<16}  {'Generated':>12}  {'Test':>12}")
print(f"    {'-'*42}")
for name, (gen_val, test_val) in stats.items():
    print(f"    {name:<16}  {gen_val:>12.1f}  {test_val:>12.1f}")


# ─────────────────────────────────────────────
# 6. VISUALISATION
# ─────────────────────────────────────────────
print("\nGenerating plots...")

hours = np.arange(24)
rng   = np.random.default_rng(SEED)

# Randomly pick profiles to display
gen_idxs  = rng.choice(len(generated_mw), size=N_PLOT,  replace=False)
test_idxs = rng.choice(len(X_test_mw),   size=N_PLOT,  replace=False)

gen_profiles  = generated_mw[gen_idxs]
test_profiles = X_test_mw[test_idxs]

gen_colors  = plt.cm.Blues(np.linspace(0.5, 0.9, N_PLOT))
test_colors = plt.cm.Oranges(np.linspace(0.5, 0.9, N_PLOT))

fig = plt.figure(figsize=(18, 14))
fig.suptitle("DDPM Inference — PJME 24-Hour Synthetic Load Profiles",
             fontsize=14, fontweight="bold", y=0.98)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── Plot A: Generated vs Real overlay ─────────
ax_a = fig.add_subplot(gs[0, :])
for i, (gp, gc) in enumerate(zip(gen_profiles, gen_colors)):
    ax_a.plot(hours, gp, color=gc, lw=1.5,
              label="Generated" if i == 0 else "_nolegend_")
for i, (tp, tc) in enumerate(zip(test_profiles, test_colors)):
    ax_a.plot(hours, tp, color=tc, lw=1.5, linestyle="--",
              label="Real (test)" if i == 0 else "_nolegend_")

ax_a.set_title(f"A.  {N_PLOT} Synthetic vs {N_PLOT} Real 24-Hour Profiles",
               fontsize=11, fontweight="bold")
ax_a.set_xlabel("Hour of Day")
ax_a.set_ylabel("Load (MW)")
ax_a.legend(fontsize=10)
ax_a.set_xticks(hours)
ax_a.grid(alpha=0.3)

# ── Plot B: Mean profile comparison ───────────
ax_b = fig.add_subplot(gs[1, :2])
std_gen  = generated_mw.std(axis=0)
std_test = X_test_mw.std(axis=0)

ax_b.plot(hours, mean_generated, color="steelblue",   lw=2.0, label="Mean generated")
ax_b.fill_between(hours,
                  mean_generated - std_gen,
                  mean_generated + std_gen,
                  alpha=0.2, color="steelblue", label="±1σ generated")

ax_b.plot(hours, mean_test, color="darkorange", lw=2.0,
          linestyle="--", label="Mean real (test)")
ax_b.fill_between(hours,
                  mean_test - std_test,
                  mean_test + std_test,
                  alpha=0.2, color="darkorange", label="±1σ real")

ax_b.set_title(f"B.  Mean Profile ± 1σ\n"
               f"Profile MAE = {profile_mae:.1f} MW  |  RMSE = {profile_rmse:.1f} MW",
               fontsize=10, fontweight="bold")
ax_b.set_xlabel("Hour of Day")
ax_b.set_ylabel("Load (MW)")
ax_b.legend(fontsize=8)
ax_b.set_xticks(hours)
ax_b.grid(alpha=0.3)

# ── Plot C: Hourly MAE bar chart ───────────────
ax_c = fig.add_subplot(gs[1, 2])
hourly_mae = np.abs(mean_generated - mean_test)
bar_colors = plt.cm.RdYlGn_r(hourly_mae / hourly_mae.max())
ax_c.bar(hours, hourly_mae, color=bar_colors, edgecolor="white", lw=0.3)
ax_c.set_title("C.  Hourly Mean-Profile\nMAE (MW)", fontsize=10, fontweight="bold")
ax_c.set_xlabel("Hour of Day")
ax_c.set_ylabel("MAE (MW)")
ax_c.set_xticks(range(0, 24, 3))
ax_c.grid(alpha=0.3, axis="y")

# ── Plot D: Load distribution comparison ──────
ax_d = fig.add_subplot(gs[2, :2])
ax_d.hist(generated_mw.flatten(), bins=60, density=True,
          alpha=0.6, color="steelblue", label=f"Generated (N={N_GENERATE})", edgecolor="white")
ax_d.hist(X_test_mw.flatten(),   bins=60, density=True,
          alpha=0.6, color="darkorange", label="Real test set", edgecolor="white")
ax_d.set_title("D.  Load Value Distribution (MW)\n"
               "Should overlap — confirms correct value range",
               fontsize=10, fontweight="bold")
ax_d.set_xlabel("Load (MW)")
ax_d.set_ylabel("Density")
ax_d.legend(fontsize=8)
ax_d.grid(alpha=0.3)

# ── Plot E: Std per hour ───────────────────────
ax_e = fig.add_subplot(gs[2, 2])
ax_e.plot(hours, std_gen,  color="steelblue",   lw=2, label="Generated σ")
ax_e.plot(hours, std_test, color="darkorange",  lw=2,
          linestyle="--",  label="Real σ")
ax_e.set_title("E.  Per-Hour Std (MW)\nCaptures variability?",
               fontsize=10, fontweight="bold")
ax_e.set_xlabel("Hour of Day")
ax_e.set_ylabel("Std (MW)")
ax_e.legend(fontsize=8)
ax_e.set_xticks(range(0, 24, 3))
ax_e.grid(alpha=0.3)

plt.savefig("inference_results.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot saved: inference_results.png")


# ─────────────────────────────────────────────
# 7. FINAL REPORT SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("INFERENCE COMPLETE — Full Summary")
print("=" * 55)
print(f"""
  Model          : UNet1D  (2.464M parameters)
  Trained epochs : {trained_epoch}
  Best val MSE   : {best_val_loss:.4f}  (noise prediction)

  Generation     : {N_GENERATE} synthetic 24-hour profiles
  MW range check : [{generated_mw.min():.0f}, {generated_mw.max():.0f}] MW  
  Test MW range  : [{X_test_mw.min():.0f}, {X_test_mw.max():.0f}] MW

  ── Mean-Profile Metrics ──────────────────────
  MAE            : {profile_mae:.2f} MW  ({100*profile_mae/mean_test.mean():.2f}% of mean load)
  RMSE           : {profile_rmse:.2f} MW  ({100*profile_rmse/mean_test.mean():.2f}% of mean load)

  ── What to check in the plots ────────────────
  Plot A  : Generated profiles should show realistic morning/
            evening peaks and overnight troughs
  Plot B  : Mean curves should be close; ±1σ bands should overlap
  Plot C  : Highest MAE hours reveal where the model struggles
            (typically shoulder hours 6–9 AM, 5–8 PM)
  Plot D  : Distribution overlap confirms correct MW range
  Plot E  : Generated std should track real std across hours

  Output : inference_results.png
""")