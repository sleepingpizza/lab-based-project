import math
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error

from unet import UNet1D
from schedule import get_schedule

# ─────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────
CKPT_PATH    = "checkpoints/best_model.pt"
SCALER_PATH  = "scaler_panama.pkl"
N_SAMPLES    = 500   # stochastic draws per window for PI estimation
N_PLOT       = 6     # individual windows to visualise
EVAL_WINDOWS = 50    # test windows to evaluate (None = all)

T    = 1000
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device : {device}\n")

# ─────────────────────────────────────────────
# 1. NOISE SCHEDULE  (must match training exactly)
# ─────────────────────────────────────────────
(betas, alpha_bar, _sqrt_alpha_bar,
 sqrt_one_minus_alpha_bar,
 sqrt_recip_alpha,
 posterior_variance) = get_schedule("cosine", T, device=device)

# ─────────────────────────────────────────────
# 2. LOAD D FROM DATASET CONFIG
# ─────────────────────────────────────────────
cfg          = np.load("dataset_config.npy")
D            = int(cfg[0])
WINDOW_SIZE  = int(cfg[1])
HORIZON      = int(cfg[2])
print(f"Dataset config : D={D}, window={WINDOW_SIZE}, horizon={HORIZON}\n")

# ─────────────────────────────────────────────
# 3. LOAD MODEL
# ─────────────────────────────────────────────
print("Loading model...")
model = UNet1D(in_channels=1, init_ch=128,
               time_emb_dim=256, condition_channels=D).to(device)

ckpt = torch.load(CKPT_PATH, map_location=device)

if "ema_model_state" in ckpt:
    model.load_state_dict(ckpt["ema_model_state"])
    print("  Loaded EMA model weights")
else:
    model.load_state_dict(ckpt["model_state"])
    print("  Loaded regular model weights (no EMA found)")

model.eval()

trained_epoch = ckpt.get("epoch", "?")
best_val_loss = ckpt.get("val_loss", float("nan"))
print(f"  Checkpoint    : epoch {trained_epoch}, val_loss = {best_val_loss:.6f}")
print(f"  Parameters    : {sum(p.numel() for p in model.parameters()):,}\n")

# ─────────────────────────────────────────────
# 4. LOAD SCALERS AND DATA
# ─────────────────────────────────────────────
scalers        = joblib.load(SCALER_PATH)
demand_scaler  = scalers["nat_demand"]   # only this one used for inverse transform

print(f"Scalers loaded from : {SCALER_PATH}")
print(f"  nat_demand fitted range : "
      f"[{demand_scaler.data_min_[0]:.2f}, {demand_scaler.data_max_[0]:.2f}] MW\n")

# X shape : (N, D, 24) — all variates, past window, used as condition
# y shape : (N, 1, 24) — nat_demand only, future window, ground truth
X_test_norm = np.load("X_test.npy")
y_test_norm = np.load("y_test.npy")

print(f"X_test (condition) : {X_test_norm.shape}  — (N, D={D}, {WINDOW_SIZE}h)")
print(f"y_test (target)    : {y_test_norm.shape}  — (N, 1, {HORIZON}h)\n")

# Squeeze y from (N, 1, 24) → (N, 24) for metric/plot convenience
y_test_norm = y_test_norm.squeeze(1)   # (N, 24)

# Select evaluation subset
if EVAL_WINDOWS is not None:
    rng      = np.random.default_rng(SEED)
    eval_idx = rng.choice(len(X_test_norm),
                          size=min(EVAL_WINDOWS, len(X_test_norm)),
                          replace=False)
    eval_idx.sort()
    X_eval = X_test_norm[eval_idx]   # (E, D, 24)
    y_eval = y_test_norm[eval_idx]   # (E, 24)
else:
    eval_idx = np.arange(len(X_test_norm))
    X_eval   = X_test_norm
    y_eval   = y_test_norm

print(f"Evaluating {len(X_eval)} windows × {N_SAMPLES} samples each...\n")


def denorm(x_scaled: np.ndarray) -> np.ndarray:
    """Inverse MinMax on nat_demand scaler. Accepts any shape."""
    flat = x_scaled.reshape(-1, 1)
    mw   = demand_scaler.inverse_transform(flat)
    return mw.reshape(x_scaled.shape)


# ─────────────────────────────────────────────
# 5. CONDITIONAL DDPM REVERSE PROCESS
# ─────────────────────────────────────────────
@torch.no_grad()
def conditional_sample(x_past_np: np.ndarray,
                       n_samples: int = N_SAMPLES) -> np.ndarray:
    """
    Generate n_samples forecast draws for one past window.

    Args:
        x_past_np : (D, 24) normalised multivariate past window
        n_samples : number of stochastic draws

    Returns:
        (n_samples, 24) normalised nat_demand forecast samples
    """
    # Condition: (D, 24) → (1, D, 24) → (n_samples, D, 24)
    cond = torch.tensor(x_past_np, dtype=torch.float32,
                        device=device).unsqueeze(0)
    cond = cond.expand(n_samples, -1, -1)        # (n_samples, D, 24)

    # Start from pure Gaussian noise — shape (n_samples, 1, 24)
    # in_channels=1 because we only forecast nat_demand
    x_t = torch.randn(n_samples, 1, 24, device=device)

    # Iterative reverse diffusion  t = T-1 → 0
    for t in reversed(range(T)):
        t_tensor = torch.full((n_samples,), t,
                              device=device, dtype=torch.long)

        eps_pred = model(x_t, t_tensor, condition=cond)   # (n_samples, 1, 24)

        beta_t         = betas[t]
        sqrt_recip_a_t = sqrt_recip_alpha[t]
        sqrt_1m_ab_t   = sqrt_one_minus_alpha_bar[t]

        # Posterior mean — Ho et al. 2020, Algorithm 2
        mu = sqrt_recip_a_t * (x_t - (beta_t / sqrt_1m_ab_t) * eps_pred)

        if t > 0:
            x_t = mu + torch.sqrt(posterior_variance[t]) * torch.randn_like(mu)
        else:
            x_t = mu   # deterministic final step

    return x_t.squeeze(1).cpu().numpy()   # (n_samples, 24)


# ─────────────────────────────────────────────
# 6. RUN EVALUATION LOOP
# ─────────────────────────────────────────────
mean_forecasts    = np.zeros((len(X_eval), HORIZON), dtype=np.float32)
lo_bands          = np.zeros((len(X_eval), HORIZON), dtype=np.float32)
hi_bands          = np.zeros((len(X_eval), HORIZON), dtype=np.float32)
all_samples_store = []

for i, x_past in enumerate(X_eval):
    samples = conditional_sample(x_past, n_samples=N_SAMPLES)  # (N_SAMPLES, 24)
    samples = np.clip(samples, 0.0, 1.0)   # prevent OOD values exploding on inverse transform

    mean_forecasts[i] = samples.mean(axis=0)
    lo_bands[i]       = np.quantile(samples, 0.025, axis=0)   # 95% PI
    hi_bands[i]       = np.quantile(samples, 0.975, axis=0)

    if i < N_PLOT:
        all_samples_store.append(samples)

    if (i + 1) % 10 == 0 or (i + 1) == len(X_eval):
        print(f"  Sampled {i+1}/{len(X_eval)} windows...", flush=True)

print()

# ─────────────────────────────────────────────
# 7. METRICS
# ─────────────────────────────────────────────
mean_fc_mw = denorm(mean_forecasts)   # (E, 24) in MW
y_eval_mw  = denorm(y_eval)           # (E, 24) in MW
lo_mw      = denorm(lo_bands)
hi_mw      = denorm(hi_bands)

print("\n" + "=" * 58)
print("FORECAST EVALUATION METRICS")
print("=" * 58)

flat_fc   = mean_fc_mw.flatten()
flat_true = y_eval_mw.flatten()

mae       = mean_absolute_error(flat_true, flat_fc)
rmse      = np.sqrt(mean_squared_error(flat_true, flat_fc))
mape      = np.mean(np.abs((flat_true - flat_fc) / (flat_true + 1e-8))) * 100
mean_load = y_eval_mw.mean()

print(f"\n  Point Forecast (mean of {N_SAMPLES} samples vs actual y_test):")
print(f"    MAE   : {mae:.2f} MW   ({100*mae/mean_load:.2f}% of mean load)")
print(f"    RMSE  : {rmse:.2f} MW   ({100*rmse/mean_load:.2f}% of mean load)")
print(f"    MAPE  : {mape:.2f}%")

in_band        = (y_eval_mw >= lo_mw) & (y_eval_mw <= hi_mw)
picp           = in_band.mean() * 100
pi_width_mean  = (hi_mw - lo_mw).mean()

print(f"\n  Probabilistic Forecast (95% Prediction Interval):")
print(f"    PICP           : {picp:.1f}%   (target ≈ 95% — "
      f"{'✓ well-calibrated' if 90 <= picp <= 98 else '⚠ check calibration'})")
print(f"    Mean PI Width  : {pi_width_mean:.1f} MW")

hourly_mae = np.abs(mean_fc_mw - y_eval_mw).mean(axis=0)
worst_hour = hourly_mae.argmax()
best_hour  = hourly_mae.argmin()
print(f"\n  Per-Hour MAE:")
print(f"    Best  hour : h{best_hour:02d}  → {hourly_mae[best_hour]:.1f} MW")
print(f"    Worst hour : h{worst_hour:02d}  → {hourly_mae[worst_hour]:.1f} MW")

# ─────────────────────────────────────────────
# 8. VISUALISATION
# ─────────────────────────────────────────────
print("\nGenerating plots...")

hours = np.arange(HORIZON)

fig = plt.figure(figsize=(18, 16))
fig.suptitle(
    "Conditional DDPM Forecast — Panama 24-Hour Electricity Demand\n"
    f"MAE={mae:.1f} MW  |  RMSE={rmse:.1f} MW  |  MAPE={mape:.2f}%  |  "
    f"PICP={picp:.1f}% (95% PI)  |  Mean PI Width={pi_width_mean:.0f} MW",
    fontsize=12, fontweight="bold", y=0.99
)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.35)

plot_positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]

for panel_i in range(min(N_PLOT, len(all_samples_store))):
    row, col = plot_positions[panel_i]
    ax = fig.add_subplot(gs[row, col])

    samples_norm  = all_samples_store[panel_i]                    # (N_SAMPLES, 24)
    samples_mw    = denorm(np.clip(samples_norm, 0, 1))
    mean_mw_panel = samples_mw.mean(axis=0)
    lo_mw_panel   = np.quantile(samples_mw, 0.025, axis=0)
    hi_mw_panel   = np.quantile(samples_mw, 0.975, axis=0)
    actual_mw     = denorm(y_eval[panel_i])                       # (24,)

    # Faint sample traces
    for s in range(min(20, N_SAMPLES)):
        ax.plot(hours, samples_mw[s], color="#90CAF9", lw=0.5, alpha=0.3)

    # 95% PI band
    ax.fill_between(hours, lo_mw_panel, hi_mw_panel,
                    color="steelblue", alpha=0.25, label="95% PI")

    # Mean forecast and actual
    ax.plot(hours, mean_mw_panel, color="steelblue",  lw=2.0, label="Mean forecast")
    ax.plot(hours, actual_mw,     color="darkorange", lw=2.0,
            linestyle="--", label="Actual")

    # Past conditioning window — nat_demand only (variate index 0)
    past_mw    = denorm(X_eval[panel_i][0, :])   # (24,) — index 0 = nat_demand
    past_hours = np.arange(-WINDOW_SIZE, 0)
    ax.plot(past_hours, past_mw, color="gray", lw=1.2,
            linestyle=":", label="Past demand (cond.)")
    ax.axvline(x=-0.5, color="gray", lw=0.8, linestyle="--")

    window_mae = mean_absolute_error(actual_mw, mean_mw_panel)
    ax.set_title(f"Window {eval_idx[panel_i]}  |  MAE={window_mae:.0f} MW",
                 fontsize=9, fontweight="bold")
    ax.set_xlabel("Hour", fontsize=8)
    ax.set_ylabel("Demand (MW)", fontsize=8)
    ax.set_xticks(range(-24, 24, 6))
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)
    if panel_i == 0:
        ax.legend(fontsize=6, loc="upper left")

# Plot G — aggregate mean profile
ax_g = fig.add_subplot(gs[2, :2])
mean_fc_profile  = mean_fc_mw.mean(axis=0)
mean_act_profile = y_eval_mw.mean(axis=0)
std_fc           = mean_fc_mw.std(axis=0)
std_act          = y_eval_mw.std(axis=0)

ax_g.plot(hours, mean_fc_profile,  color="steelblue",  lw=2.0, label="Mean forecast")
ax_g.fill_between(hours,
                  mean_fc_profile - std_fc, mean_fc_profile + std_fc,
                  alpha=0.2, color="steelblue", label="±1σ forecast")
ax_g.plot(hours, mean_act_profile, color="darkorange", lw=2.0,
          linestyle="--", label="Mean actual")
ax_g.fill_between(hours,
                  mean_act_profile - std_act, mean_act_profile + std_act,
                  alpha=0.2, color="darkorange", label="±1σ actual")
ax_g.set_title(
    f"G.  Aggregate Mean Profile ± 1σ  (N={len(X_eval)} windows)\n"
    f"Profile MAE = {mean_absolute_error(mean_act_profile, mean_fc_profile):.1f} MW",
    fontsize=10, fontweight="bold"
)
ax_g.set_xlabel("Hour of Day")
ax_g.set_ylabel("Demand (MW)")
ax_g.set_xticks(hours)
ax_g.legend(fontsize=8)
ax_g.grid(alpha=0.3)

# Plot H — per-hour MAE bar chart
ax_h = fig.add_subplot(gs[2, 2])
bar_colors = plt.cm.RdYlGn_r(hourly_mae / hourly_mae.max())
ax_h.bar(hours, hourly_mae, color=bar_colors, edgecolor="white", lw=0.3)
ax_h.set_title("H.  Hourly MAE (MW)\n(red = worst, green = best)",
               fontsize=10, fontweight="bold")
ax_h.set_xlabel("Hour of Day")
ax_h.set_ylabel("MAE (MW)")
ax_h.set_xticks(range(0, 24, 3))
ax_h.grid(alpha=0.3, axis="y")

plt.savefig("panama_inference_results.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot saved: panama_inference_results.png")

# ─────────────────────────────────────────────
# 9. FINAL REPORT
# ─────────────────────────────────────────────
print("\n" + "=" * 58)
print("INFERENCE COMPLETE — Summary")
print("=" * 58)
print(f"""
  Dataset           : Panama electricity demand (multivariate)
  Model             : Conditional UNet1D  (in_ch=1, cond_ch=D={D})
  Trained epochs    : {trained_epoch}
  Best val MSE      : {best_val_loss:.6f}  (noise prediction loss)

  Evaluated on      : {len(X_eval)} test windows
  Samples per window: {N_SAMPLES}

  ── Point Forecast ──────────────────────────────
  MAE               : {mae:.2f} MW  ({100*mae/mean_load:.2f}% of mean load)
  RMSE              : {rmse:.2f} MW  ({100*rmse/mean_load:.2f}% of mean load)
  MAPE              : {mape:.2f}%

  ── Probabilistic Forecast (95% PI) ─────────────
  PICP              : {picp:.1f}%  (target ≈ 95%)
  Mean PI Width     : {pi_width_mean:.1f} MW

  ── Per-Hour ────────────────────────────────────
  Best  hour        : h{best_hour:02d}  → {hourly_mae[best_hour]:.1f} MW MAE
  Worst hour        : h{worst_hour:02d}  → {hourly_mae[worst_hour]:.1f} MW MAE

  Output            : panama_inference_results.png
""")