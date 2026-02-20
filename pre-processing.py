import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

DATA_PATH   = "PJME_hourly.csv"   
WINDOW_SIZE = 24                 
HORIZON     = 24                  
STEP        = 1                    
TRAIN_RATIO = 0.80
SCALER_PATH = "scaler_pjme.pkl"   

print("*" * 55)
print("STEP 1 — Loading and parsing timestamps")
print("*" * 55)

df = pd.read_csv(DATA_PATH)
print(f"  Raw shape          : {df.shape}")
print(f"  Columns            : {df.columns.tolist()}")

df.rename(columns={"Datetime": "timestamp", "PJME_MW": "load"}, inplace=True)

df["timestamp"] = pd.to_datetime(df["timestamp"], infer_datetime_format=True)

df.sort_values("timestamp", inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"  Date range         : {df['timestamp'].min()}  →  {df['timestamp'].max()}")
print("\n" + "*" * 55)
print("STEP 2 — Auditing timestamp integrity")
print("*" * 55)

n_dupes = df.duplicated(subset="timestamp").sum()
print(f"  Duplicate timestamps : {n_dupes}")
if n_dupes > 0:
    df = df.drop_duplicates(subset="timestamp", keep="first")
    print(f"  → Dropped duplicates. New shape: {df.shape}")

full_index = pd.date_range(
    start=df["timestamp"].min(),
    end=df["timestamp"].max(),
    freq="h"
)
df = df.set_index("timestamp").reindex(full_index)
df.index.name = "timestamp"

n_missing = df["load"].isna().sum()
print(f"  Missing hours after reindex : {n_missing}  "
      f"({100 * n_missing / len(df):.2f}% of full grid)")

gap_mask  = df["load"].isna()
gap_sizes = (gap_mask != gap_mask.shift()).cumsum()[gap_mask].value_counts()
if not gap_sizes.empty:
    print(f"  Largest single gap         : {gap_sizes.max()} hours")
    if gap_sizes.max() > 24:
        print("WARNING: gap > 24 h detected — consider removing that segment.")

df["load"] = df["load"].interpolate(method="linear").ffill().bfill()
df.reset_index(inplace=True)

print(f"  Missing after interpolation : {df['load'].isna().sum()}")
print(f"  Final clean shape           : {df.shape}")

print("\n" + "=" * 55)
print("STEP 3 — MinMaxScaler normalisation")
print("=" * 55)

n_total       = len(df)
train_cutoff  = int(n_total * TRAIN_RATIO)

scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(df["load"].values[:train_cutoff].reshape(-1, 1))

df["load_scaled"] = scaler.transform(df["load"].values.reshape(-1, 1))

print(f"  Scaler fit on first {train_cutoff} rows (training data only)")
print(f"  Original  range : [{df['load'].min():.1f}, {df['load'].max():.1f}] MW")
print(f"  Scaled    range : [{df['load_scaled'].min():.4f}, {df['load_scaled'].max():.4f}]")

joblib.dump(scaler, SCALER_PATH)
print(f"  Scaler saved to : {SCALER_PATH}")

print("\n" + "*" * 55)
print("STEP 4 — Creating sliding window samples")
print("*" * 55)
series = df["load_scaled"].values
total_len = WINDOW_SIZE + HORIZON 

X, y = [], []
for t in range(0, len(series) - total_len + 1, STEP):
    X.append(series[t          : t + WINDOW_SIZE])
    y.append(series[t + WINDOW_SIZE : t + total_len])

X = np.array(X, dtype=np.float32)  
y = np.array(y, dtype=np.float32) 

print(f"  Total windows created : {len(X):,}")
print(f"  X shape : {X.shape}   (samples × input_window)")
print(f"  y shape : {y.shape}   (samples × forecast_horizon)")

print("\n" + "*" * 55)
print("STEP 5 — Chronological train / test split (80 / 20)")
print("*" * 55)

split_idx = int(len(X) * TRAIN_RATIO)

X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

train_end_ts = df["timestamp"].iloc[split_idx + WINDOW_SIZE]
test_start_ts = df["timestamp"].iloc[split_idx + WINDOW_SIZE + 1]

print(f"  Split index           : {split_idx:,}")
print(f"  Training samples      : {len(X_train):,}   "
      f"(up to ~ {train_end_ts.date()})")
print(f"  Test samples          : {len(X_test):,}   "
      f"(from ~ {test_start_ts.date()})")
print(f"  X_train shape         : {X_train.shape}")
print(f"  X_test  shape         : {X_test.shape}")

print("\n" + "*" * 55)
print("STEP 6 — Saving arrays")
print("*" * 55)

np.save("X_train.npy", X_train)
np.save("X_test.npy",  X_test)
np.save("y_train.npy", y_train)
np.save("y_test.npy",  y_test)

print("  Saved: X_train.npy, X_test.npy, y_train.npy, y_test.npy")
print("  Load later with: X_train = np.load('X_train.npy')")

print("\n" + "=" * 55)
print("STEP 7 — Sanity check plots")
print("=" * 55)

fig, axes = plt.subplots(3, 1, figsize=(14, 10))
fig.suptitle("PJME Preprocessing — Sanity Checks", fontsize=14, fontweight="bold")

axes[0].plot(df["timestamp"], df["load_scaled"], lw=0.4, color="steelblue", label="Scaled load")
axes[0].axvline(x=df["timestamp"].iloc[split_idx], color="red", lw=1.5,
                linestyle="--", label=f"Train/Test split (~{df['timestamp'].iloc[split_idx].date()})")
axes[0].set_title("A. Full normalised series with train/test boundary")
axes[0].set_ylabel("Scaled Load [0,1]")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

sample_idx = 1000
axes[1].plot(range(WINDOW_SIZE),
             X_train[sample_idx], color="steelblue", lw=1.5, label="Input (24 h)")
axes[1].plot(range(WINDOW_SIZE, WINDOW_SIZE + HORIZON),
             y_train[sample_idx], color="darkorange", lw=1.5, linestyle="--", label="Target (next 24 h)")
axes[1].axvline(x=WINDOW_SIZE - 0.5, color="gray", linestyle=":", lw=1)
axes[1].set_title(f"B. Example window (training sample #{sample_idx})")
axes[1].set_xlabel("Hour offset")
axes[1].set_ylabel("Scaled Load")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)


axes[2].hist(df["load_scaled"], bins=80, color="steelblue", edgecolor="white", lw=0.3)
axes[2].set_title("C. Distribution of normalised load values")
axes[2].set_xlabel("Scaled Load")
axes[2].set_ylabel("Frequency")
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("pjme_preprocessing_checks.png", dpi=150)
plt.show()
print("  Plot saved: pjme_preprocessing_checks.png")

print("\n" + "=" * 55)
print("PREPROCESSING COMPLETE — Summary")
print("=" * 55)
print(f"  Clean series length : {len(df):,} hours")
print(f"  X_train : {X_train.shape}  |  y_train : {y_train.shape}")
print(f"  X_test  : {X_test.shape}   |  y_test  : {y_test.shape}")
print(f"  Scaler  : {SCALER_PATH}")