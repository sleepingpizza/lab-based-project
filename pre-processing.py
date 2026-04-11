import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import MinMaxScaler

DATA_PATH   = "continuous_dataset.csv"
WINDOW_SIZE = 24
HORIZON     = 24
STEP        = 1
TRAIN_RATIO = 0.80
SCALER_PATH = "scaler_panama.pkl"

TARGET_COL = "nat_demand"

# All 3 weather stations, plus calendar flags
FEATURE_COLS = [
    "nat_demand",
    "T2M_toc", "QV2M_toc", "TQL_toc", "W2M_toc",
    "T2M_san", "QV2M_san", "TQL_san", "W2M_san",
    "T2M_dav", "QV2M_dav", "TQL_dav", "W2M_dav",
    "holiday", "school",
]

print("=" * 55)
print("STEP 1 — Load and parse")
print("=" * 55)

df = pd.read_csv(DATA_PATH)
print(f"  Raw shape    : {df.shape}")
print(f"  Columns      : {df.columns.tolist()}")

df.rename(columns={"datetime": "timestamp"}, inplace=True)
df["timestamp"] = pd.to_datetime(df["timestamp"])
df.sort_values("timestamp", inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"  Date range   : {df['timestamp'].min()} → {df['timestamp'].max()}")

# Holiday_ID is just an identifier — drop it, we keep the binary 'holiday' flag
if "Holiday_ID" in df.columns:
    df.drop(columns=["Holiday_ID"], inplace=True)
    print("  Dropped Holiday_ID (keeping binary 'holiday' flag)")

print("\n" + "=" * 55)
print("STEP 2 — Temporal feature engineering")
print("=" * 55)

# Cyclic encodings — sin/cos so hour 23 is adjacent to hour 0
df["hour_sin"]  = np.sin(2 * np.pi * df["timestamp"].dt.hour      / 24)
df["hour_cos"]  = np.cos(2 * np.pi * df["timestamp"].dt.hour      / 24)
df["dow_sin"]   = np.sin(2 * np.pi * df["timestamp"].dt.dayofweek / 7)
df["dow_cos"]   = np.cos(2 * np.pi * df["timestamp"].dt.dayofweek / 7)
df["month_sin"] = np.sin(2 * np.pi * df["timestamp"].dt.month     / 12)
df["month_cos"]  = np.cos(2 * np.pi * df["timestamp"].dt.month     / 12)

TEMPORAL_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos",
                 "month_sin", "month_cos"]

FEATURE_COLS_FULL = FEATURE_COLS + TEMPORAL_COLS
D = len(FEATURE_COLS_FULL)

print(f"  Base features      : {len(FEATURE_COLS)}")
print(f"  Temporal features  : {len(TEMPORAL_COLS)}")
print(f"  Total D (variates) : {D}")

print("\n" + "=" * 55)
print("STEP 3 — Reindex to full hourly grid, audit and interpolate")
print("=" * 55)

full_index = pd.date_range(
    start=df["timestamp"].min(),
    end=df["timestamp"].max(),
    freq="h"
)
df = df.set_index("timestamp").reindex(full_index)
df.index.name = "timestamp"

for col in FEATURE_COLS:
    n_miss = df[col].isna().sum()
    if n_miss > 0:
        print(f"  {col:15s} : {n_miss} missing → interpolating")
        df[col] = df[col].interpolate(method="linear").ffill().bfill()
    else:
        print(f"  {col:15s} : no missing values")

# Recompute temporal features after reindex (index is now the timestamp)
df["hour_sin"]  = np.sin(2 * np.pi * df.index.hour      / 24)
df["hour_cos"]  = np.cos(2 * np.pi * df.index.hour      / 24)
df["dow_sin"]   = np.sin(2 * np.pi * df.index.dayofweek / 7)
df["dow_cos"]   = np.cos(2 * np.pi * df.index.dayofweek / 7)
df["month_sin"] = np.sin(2 * np.pi * df.index.month     / 12)
df["month_cos"] = np.cos(2 * np.pi * df.index.month     / 12)

# holiday and school are binary — fill gaps with 0
for col in ["holiday", "school"]:
    df[col] = df[col].fillna(0).astype(float)

df.reset_index(inplace=True)
print(f"\n  Final shape after reindex : {df.shape}")

print("\n" + "=" * 55)
print("STEP 4 — Per-variate MinMaxScaler (fit on train split only)")
print("=" * 55)

n_total      = len(df)
train_cutoff = int(n_total * TRAIN_RATIO)

scalers    = {}
scaled_cols = []

for col in FEATURE_COLS_FULL:
    sc = MinMaxScaler(feature_range=(0, 1))
    sc.fit(df[col].values[:train_cutoff].reshape(-1, 1))
    scaled_name = f"{col}_scaled"
    df[scaled_name] = sc.transform(df[col].values.reshape(-1, 1))
    scalers[col] = sc
    scaled_cols.append(scaled_name)
    print(f"  {col:20s} [{df[col].min():8.3f}, {df[col].max():8.3f}]"
          f"  →  [{df[scaled_name].min():.4f}, {df[scaled_name].max():.4f}]")

joblib.dump(scalers, SCALER_PATH)
print(f"\n  All {D} scalers saved to : {SCALER_PATH}")

print("\n" + "=" * 55)
print("STEP 5 — Sliding window construction  (N, D, 24)")
print("=" * 55)

data_matrix = df[scaled_cols].values.astype(np.float32)  # (T, D)
total_len   = WINDOW_SIZE + HORIZON

X, y = [], []
for t in range(0, len(data_matrix) - total_len + 1, STEP):
    X.append(data_matrix[t            : t + WINDOW_SIZE].T)           # (D, 24)
    y.append(data_matrix[t + WINDOW_SIZE : t + total_len, 0:1].T)     # (1, 24) — nat_demand only
    
X = np.array(X, dtype=np.float32)   # (N, D, 24)
y = np.array(y, dtype=np.float32)   # (N, 1, 24)

print(f"  Windows created : {len(X):,}")
print(f"  X shape         : {X.shape}   (N, D={D}, window={WINDOW_SIZE})")
print(f"  y shape         : {y.shape}   (N, 1, horizon={HORIZON})")

print("\n" + "=" * 55)
print("STEP 6 — Chronological 80/20 train/test split")
print("=" * 55)

split_idx = int(len(X) * TRAIN_RATIO)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

train_end   = df["timestamp"].iloc[split_idx + WINDOW_SIZE]
test_start  = df["timestamp"].iloc[split_idx + WINDOW_SIZE + 1]
print(f"  Train : {X_train.shape}  up to   {train_end.date()}")
print(f"  Test  : {X_test.shape}  from  {test_start.date()}")

np.save("X_train.npy", X_train)
np.save("X_test.npy",  X_test)
np.save("y_train.npy", y_train)
np.save("y_test.npy",  y_test)

# Save D so train.py and inference.py can read it without hardcoding
np.save("dataset_config.npy", np.array([D, WINDOW_SIZE, HORIZON], dtype=np.int32))

print("\n  Saved: X_train.npy, X_test.npy, y_train.npy, y_test.npy")
print("  Saved: dataset_config.npy  →  [D, WINDOW_SIZE, HORIZON]")

print("\n" + "=" * 55)
print("STEP 7 — Sanity check plots")
print("=" * 55)

fig, axes = plt.subplots(3, 1, figsize=(14, 11))
fig.suptitle("Panama Dataset — Preprocessing Sanity Checks",
             fontsize=13, fontweight="bold")

# Plot A: full target series with split line
axes[0].plot(df["timestamp"], df["nat_demand_scaled"],
             lw=0.4, color="steelblue", label="nat_demand (scaled)")
axes[0].axvline(x=df["timestamp"].iloc[train_cutoff],
                color="red", lw=1.5, linestyle="--",
                label=f"train/test split ({df['timestamp'].iloc[train_cutoff].date()})")
axes[0].set_title("A. Scaled nat_demand with train/test boundary")
axes[0].set_ylabel("Scaled demand [0,1]")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

# Plot B: one example window — 4 weather variates overlaid
sample_idx = 500
weather_cols_idx = {
    "nat_demand": 0,
    "T2M_toc":    1,
    "T2M_san":    5,
    "T2M_dav":    9,
}
colors = ["steelblue", "darkorange", "green", "red"]
for (label, idx), color in zip(weather_cols_idx.items(), colors):
    axes[1].plot(range(WINDOW_SIZE), X_train[sample_idx, idx, :],
                 lw=1.2, label=label, color=color)
axes[1].set_title(f"B. Example input window (sample #{sample_idx}) — selected variates")
axes[1].set_xlabel("Hour offset")
axes[1].set_ylabel("Scaled value")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

# Plot C: past → future for nat_demand only
axes[2].plot(range(WINDOW_SIZE),
             X_train[sample_idx, 0, :],
             lw=1.5, color="steelblue", label="past 24h (condition)")
axes[2].plot(range(WINDOW_SIZE, WINDOW_SIZE + HORIZON),
             y_train[sample_idx, 0, :],
             lw=1.5, color="darkorange", linestyle="--", label="next 24h (target)")
axes[2].axvline(x=WINDOW_SIZE - 0.5, color="gray", linestyle=":", lw=1)
axes[2].set_title("C. Past → future split for nat_demand (target variate)")
axes[2].set_xlabel("Hour offset")
axes[2].set_ylabel("Scaled demand")
axes[2].legend(fontsize=8)
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("panama_preprocessing_checks.png", dpi=150)
plt.show()
print("  Plot saved: panama_preprocessing_checks.png")

print("\n" + "=" * 55)
print("PREPROCESSING COMPLETE — Summary")
print("=" * 55)
print(f"  D (total variates)  : {D}")
print(f"  Breakdown           : {len(FEATURE_COLS)} base + {len(TEMPORAL_COLS)} temporal")
print(f"  X_train             : {X_train.shape}")
print(f"  y_train             : {y_train.shape}")
print(f"  X_test              : {X_test.shape}")
print(f"  y_test              : {y_test.shape}")
print(f"  Scaler              : {SCALER_PATH}  ({D} scalers inside)")
print(f"\n  → Pass D={D} to UNet1D as condition_channels")