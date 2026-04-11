import os
import math
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
import matplotlib.pyplot as plt

# ── Import your model ─────────────────────────────────────────────────────────
from unet import UNet1D

# ─────────────────────────────────────────────
# 0. CONFIG  — change these to tune your run
# ─────────────────────────────────────────────
CONFIG = {
    # Diffusion schedule (must match forward_diffusion.py exactly)
    "T"          : 1000,
    "beta_start" : 1e-4,
    "beta_end"   : 0.02,

    # Training
    "epochs"     : 200,
    "batch_size" : 64,       # 256 fits comfortably in most 4–8 GB GPUs
    "lr"         : 1e-4,      # Adam default for diffusion models
    "lr_warmup"  : 500,       # linear warmup steps (helps early stability)

    # Regularisation
    "grad_clip"  : 1.0,       # gradient clipping — prevents early spikes

    # EMA — smooths weights for better sample quality at inference
    "ema_decay"  : 0.9999,

    # Checkpointing
    "save_every" : 10,        # save checkpoint every N epochs
    "ckpt_dir"   : "checkpoints",

    # Reproducibility
    "seed"       : 42,
}

SEED = CONFIG["seed"]
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device : {device}")
print(f"Config       : {CONFIG}\n")

os.makedirs(CONFIG["ckpt_dir"], exist_ok=True)


# ─────────────────────────────────────────────
# 1. NOISE SCHEDULE  (identical to forward_diffusion.py)
# ─────────────────────────────────────────────
T       = CONFIG["T"]
from schedule import get_schedule

(betas, alpha_bar, sqrt_alpha_bar,
 sqrt_one_minus_alpha_bar, _sqrt_recip_alpha,
 _posterior_variance) = get_schedule("cosine", T, device=device)

alphas = 1.0 - betas


def q_sample(x_0: torch.Tensor,
             t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Closed-form forward diffusion: x_0 → x_t in one step.
    x_t = √ᾱ_t · x_0  +  √(1-ᾱ_t) · ε,   ε ~ N(0,I)

    Returns:
        x_t  : noisy sample (B, 1, 24)
        eps  : the noise added — this is what the network learns to predict
    """
    sqrt_ab     = sqrt_alpha_bar[t].view(-1, 1, 1)
    sqrt_one_ab = sqrt_one_minus_alpha_bar[t].view(-1, 1, 1)
    eps         = torch.randn_like(x_0)
    x_t         = sqrt_ab * x_0 + sqrt_one_ab * eps
    return x_t, eps


def sample_timesteps(batch_size: int) -> torch.Tensor:
    """Uniform random timestep sampling — one per sample in batch."""
    return torch.randint(0, T, (batch_size,), device=device)


# ─────────────────────────────────────────────
# 2. DATASET
# ─────────────────────────────────────────────
class WindowDataset(Dataset):
    """
    Wraps numpy windows into a PyTorch Dataset.

    Stores paired past (X) and future (y) windows:
        X : (N, 24) → (N, 1, 24)  — conditioning context (past)
        y : (N, 24) → (N, 1, 24)  — forecast target (future, will be noised)
    """
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)   # (N, D, 24) — already correct shape
        self.y = torch.tensor(y, dtype=torch.float32)   # (N, 1, 24) — already correct shape

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]   # (1, 24), (1, 24)


print("Loading data...")
X_train = np.load("X_train.npy")
y_train = np.load("y_train.npy")
X_test  = np.load("X_test.npy")
y_test  = np.load("y_test.npy")
print(f"  X_train : {X_train.shape}  |  X_test : {X_test.shape}")
print(f"  y_train : {y_train.shape}  |  y_test : {y_test.shape}")

train_dataset = WindowDataset(X_train, y_train)
test_dataset  = WindowDataset(X_test,  y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size  = CONFIG["batch_size"],
    shuffle     = True,           # shuffle within training is fine — no temporal dependency
    num_workers = 0,              # set to 2–4 if on Linux
    pin_memory  = False,
    drop_last   = True,           # avoids a partial batch that could skew loss
)

test_loader = DataLoader(
    test_dataset,
    batch_size  = CONFIG["batch_size"],
    shuffle     = False,
    num_workers = 0,
    pin_memory  = False,
    drop_last   = False,
)

print(f"  Train batches : {len(train_loader)}  |  Test batches : {len(test_loader)}\n")


# ─────────────────────────────────────────────
# 3. MODEL, EMA, OPTIMISER, SCHEDULER
# ─────────────────────────────────────────────
cfg = np.load("dataset_config.npy")
D   = int(cfg[0])
print(f"  Dataset: D={D} variates")

model = UNet1D(in_channels=1, init_ch=128,
               time_emb_dim=256, condition_channels=D).to(device)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model parameters : {n_params:,}  ({n_params/1e6:.3f}M)")

# EMA tracks a smoothed copy of the model weights.  The EMA model is not
# trained directly — it is updated after every gradient step by blending the
# current weights into the running average.  At inference, EMA weights produce
# noticeably better samples than the raw model weights.
ema_model = AveragedModel(
    model,
    multi_avg_fn=get_ema_multi_avg_fn(CONFIG["ema_decay"])
)

optimiser = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])

# Cosine annealing LR schedule: decays lr smoothly to ~0 over all epochs
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimiser, T_max=CONFIG["epochs"], eta_min=1e-6
)

# Linear warmup: ramp lr from 0 → base_lr over first lr_warmup steps
def warmup_lambda(step: int) -> float:
    if step < CONFIG["lr_warmup"]:
        return step / max(1, CONFIG["lr_warmup"])
    return 1.0

warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, warmup_lambda)
global_step = 0


# ─────────────────────────────────────────────
# 4. TRAINING & VALIDATION STEPS
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, optimiser) -> float:
    """
    One full pass over the training set.

    For each batch:
      1. Sample random timesteps t ~ Uniform{0,...,T-1}
      2. Apply closed-form forward diffusion → x_t, ε
      3. Predict noise: ε̂ = model(x_t, t)
      4. Loss = MSE(ε̂, ε)
      5. Backprop + clip gradients + step optimiser + update EMA

    Returns:
        mean loss over all batches
    """
    global global_step
    model.train()
    total_loss = 0.0

    for x_past, y_future in loader:
        x_past   = x_past.to(device)                 # (B, 1, 24) — conditioning context
        y_future = y_future.to(device)               # (B, 1, 24) — what we're forecasting
        B        = x_past.shape[0]

        # Sample random timesteps
        t   = sample_timesteps(B)                    # (B,)

        # Forward diffusion → noise the FUTURE window
        x_t, eps = q_sample(y_future, t)             # (B,1,24), (B,1,24)

        # Predict noise, conditioning on PAST window
        eps_pred  = model(x_t, t, condition=x_past)  # (B,1,24)

        # Simplified DDPM loss: MSE between predicted and actual noise
        loss = F.mse_loss(eps_pred, eps)

        # Backward pass
        optimiser.zero_grad()
        loss.backward()

        # Gradient clipping — prevents instability in early training
        nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])

        optimiser.step()

        # Update EMA weights after every gradient step
        ema_model.update_parameters(model)

        # Warmup scheduler steps every gradient update (not every epoch)
        if global_step < CONFIG["lr_warmup"]:
            warmup_scheduler.step()
        global_step += 1

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader) -> float:
    """
    Validation pass — no gradients, no parameter updates.
    Uses the same MSE loss to track generalisation.
    """
    model.eval()
    total_loss = 0.0

    for x_past, y_future in loader:
        x_past   = x_past.to(device)
        y_future = y_future.to(device)
        B        = x_past.shape[0]
        t        = sample_timesteps(B)
        x_t, eps = q_sample(y_future, t)
        eps_pred = model(x_t, t, condition=x_past)
        loss = F.mse_loss(eps_pred, eps)
        total_loss += loss.item()

    return total_loss / len(loader)


# ─────────────────────────────────────────────
# 5. MAIN TRAINING LOOP
# ─────────────────────────────────────────────
print("=" * 55)
print("TRAINING")
print("=" * 55)

train_losses, val_losses = [], []
best_val_loss = float("inf")
log_path      = "training_log.csv"

# Write CSV header
with open(log_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "train_loss", "val_loss", "lr"])

for epoch in range(1, CONFIG["epochs"] + 1):

    train_loss = train_one_epoch(model, train_loader, optimiser)
    val_loss   = validate(model, test_loader)

    # Cosine LR step (after warmup)
    if global_step >= CONFIG["lr_warmup"]:
        scheduler.step()

    current_lr = optimiser.param_groups[0]["lr"]

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    # ── Console log ───────────────────────────
    print(f"Epoch [{epoch:>3}/{CONFIG['epochs']}]  "
          f"Train Loss: {train_loss:.6f}  |  "
          f"Val Loss: {val_loss:.6f}  |  "
          f"LR: {current_lr:.2e}")

    # ── CSV log ───────────────────────────────
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([epoch, f"{train_loss:.8f}", f"{val_loss:.8f}", f"{current_lr:.2e}"])

    # ── Save best model ───────────────────────
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            "epoch"           : epoch,
            "model_state"     : model.state_dict(),
            "ema_model_state" : ema_model.module.state_dict(),
            "optim_state"     : optimiser.state_dict(),
            "val_loss"        : val_loss,
            "config"          : CONFIG,
        }, os.path.join(CONFIG["ckpt_dir"], "best_model.pt"))

    # ── Periodic checkpoint ───────────────────
    if epoch % CONFIG["save_every"] == 0:
        torch.save({
            "epoch"           : epoch,
            "model_state"     : model.state_dict(),
            "ema_model_state" : ema_model.module.state_dict(),
            "optim_state"     : optimiser.state_dict(),
            "val_loss"        : val_loss,
            "config"          : CONFIG,
        }, os.path.join(CONFIG["ckpt_dir"], f"ckpt_epoch{epoch:03d}.pt"))
        print(f"  → Checkpoint saved: ckpt_epoch{epoch:03d}.pt")


# ─────────────────────────────────────────────
# 6. LOSS CURVE PLOT
# ─────────────────────────────────────────────
epochs_range = range(1, CONFIG["epochs"] + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("DDPM Training — PJME 24-hour Load Sequences",
             fontsize=13, fontweight="bold")

# ── Left: raw loss curves ─────────────────────
axes[0].plot(epochs_range, train_losses, label="Train loss", color="steelblue", lw=1.5)
axes[0].plot(epochs_range, val_losses,   label="Val loss",   color="darkorange",
             lw=1.5, linestyle="--")
axes[0].axhline(best_val_loss, color="red", lw=1, linestyle=":",
                label=f"Best val: {best_val_loss:.5f}")
axes[0].set_title("MSE Loss vs Epoch")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

# ── Right: log-scale (reveals early convergence dynamics) ────────────
axes[1].semilogy(epochs_range, train_losses, label="Train loss",
                 color="steelblue", lw=1.5)
axes[1].semilogy(epochs_range, val_losses,   label="Val loss",
                 color="darkorange", lw=1.5, linestyle="--")
axes[1].set_title("MSE Loss vs Epoch (log scale)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("MSE Loss (log)")
axes[1].legend()
axes[1].grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("loss_curve.png", dpi=150, bbox_inches="tight")
plt.close()

print("\n" + "=" * 55)
print("TRAINING COMPLETE")
print("=" * 55)
print(f"  Best val loss       : {best_val_loss:.6f}")
print(f"  Best model saved    : {CONFIG['ckpt_dir']}/best_model.pt")
print(f"  Loss curve saved    : loss_curve.png")
print(f"  Training log saved  : {log_path}")
print("""
  Next step — Reverse (Sampling) Process:
  ─────────────────────────────────────────
  Load best_model.pt, then iteratively denoise:
    x_T ~ N(0, I)
    for t = T-1 down to 0:
        ε̂ = model(x_t, t)
        x_{t-1} = (1/√α_t) · (x_t - β_t/√(1-ᾱ_t) · ε̂) + σ_t · z
    x_0 → inverse_transform → MW predictions
""")