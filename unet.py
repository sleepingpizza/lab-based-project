import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchinfo import summary   

SEED = 42
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, base_dim: int = 128):
        super().__init__()
        assert base_dim % 2 == 0, "base_dim must be even"
        self.base_dim = base_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half   = self.base_dim // 2

        freqs  = torch.exp(
            -math.log(10000) * torch.arange(half, device=device) / (half - 1)
        )                                         # (half,)

        args   = t[:, None].float() * freqs[None, :]

        emb    = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return emb


class TimestepEmbedder(nn.Module):
    def __init__(self, base_dim: int = 128, time_emb_dim: int = 256):
        super().__init__()
        self.sin_emb = SinusoidalPositionEmbedding(base_dim)
        self.mlp = nn.Sequential(
            nn.Linear(base_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.sin_emb(t))

class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int,
                 time_emb_dim: int = 256, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2

        self.norm1  = nn.GroupNorm(num_groups=min(8, in_ch), num_channels=in_ch)
        self.conv1  = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad)

        self.norm2  = nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch)
        self.conv2  = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad)

        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_ch)
        )

        self.skip = (
            nn.Conv1d(in_ch, out_ch, kernel_size=1)
            if in_ch != out_ch else nn.Identity()
        )

        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
       
        h = self.act(self.norm1(x))
        h = self.conv1(h)

        h = h + self.time_proj(t_emb)[:, :, None]

        h = self.act(self.norm2(h))
        h = self.conv2(h)

        return h + self.skip(x)


class DownBlock(nn.Module):

    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int = 256):
        super().__init__()
        self.res = ResBlock1D(in_ch, out_ch, time_emb_dim)
        self.down = nn.Conv1d(out_ch, out_ch, kernel_size=3,
                              stride=2, padding=1)  

    def forward(self, x: torch.Tensor,
                t_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        
        skip   = self.res(x, t_emb)
        x_down = self.down(skip)
        return x_down, skip


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int = 256):
        super().__init__()
        self.res = ResBlock1D(in_ch * 2, out_ch, time_emb_dim)
        self.upsample_conv = nn.Conv1d(in_ch, in_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor,
                t_emb: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.upsample_conv(x)

        if x.shape[-1] != skip.shape[-1]:
            x = F.pad(x, (0, skip.shape[-1] - x.shape[-1]))

        x = torch.cat([x, skip], dim=1)   # (B, in_ch*2, L*2)
        return self.res(x, t_emb)


class UNet1D(nn.Module):
    
    def __init__(self, in_channels: int = 1,
                 init_ch: int = 64,
                 time_emb_dim: int = 256):
        super().__init__()

        ch1 = init_ch        # 64
        ch2 = init_ch * 2    # 128
        ch3 = init_ch * 4    # 256

        self.time_emb = TimestepEmbedder(base_dim=128, time_emb_dim=time_emb_dim)

        self.init_conv = nn.Conv1d(in_channels, ch1, kernel_size=3, padding=1)

        self.down1 = DownBlock(ch1, ch2, time_emb_dim)
        self.down2 = DownBlock(ch2, ch3, time_emb_dim)

        self.bottleneck1 = ResBlock1D(ch3, ch3, time_emb_dim)
        self.bottleneck2 = ResBlock1D(ch3, ch3, time_emb_dim)

        self.up1 = UpBlock(ch3, ch2, time_emb_dim)
        self.up2 = UpBlock(ch2, ch1, time_emb_dim)

        self.out_norm = nn.GroupNorm(num_groups=min(8, ch1), num_channels=ch1)
        self.out_conv = nn.Conv1d(ch1, in_channels, kernel_size=1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        
        t_emb = self.time_emb(t)                    

        x = self.init_conv(x_t)                    
        x, skip1 = self.down1(x, t_emb)             

        x, skip2 = self.down2(x, t_emb)             

        x = self.bottleneck1(x, t_emb)              
        x = self.bottleneck2(x, t_emb)             

        x = self.up1(x, skip2, t_emb)               
        x = self.up2(x, skip1, t_emb)               

        x = F.silu(self.out_norm(x))              
        eps_pred = self.out_conv(x)               

        return eps_pred


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def verify_architecture():
    print("=" * 55)
    print("ARCHITECTURE VERIFICATION")
    print("=" * 55)

    model = UNet1D(in_channels=1, init_ch=64, time_emb_dim=256).to(device)

    B  = 8
    x_t = torch.randn(B, 1, 24, device=device)         
    t   = torch.randint(0, 1000, (B,), device=device)    

    with torch.no_grad():
        eps_pred = model(x_t, t)

    print(f"\n  Input  x_t   shape : {x_t.shape}")
    print(f"  Input  t     shape : {t.shape}")
    print(f"  Output ε̂    shape : {eps_pred.shape}")

    assert eps_pred.shape == x_t.shape, \
        f"Shape mismatch! Got {eps_pred.shape}, expected {x_t.shape}"
    print(f"\n  ✓ Output shape matches input shape: {eps_pred.shape}")

    n_params = count_parameters(model)
    print(f"  ✓ Trainable parameters: {n_params:,}  "
          f"({n_params/1e6:.3f}M)")

    x_t_g = torch.randn(B, 1, 24, device=device, requires_grad=False)
    t_g   = torch.randint(0, 1000, (B,), device=device)
    out   = model(x_t_g, t_g)
    loss  = out.mean()
    loss.backward()
    print(f"  ✓ Backward pass OK — loss = {loss.item():.6f}")

    print("\n  Sinusoidal embedding sanity check:")
    embedder = TimestepEmbedder().to(device)
    t_same  = torch.tensor([100, 100, 500], device=device)
    embs    = embedder(t_same)
    print(f"    emb(t=100) == emb(t=100) : "
          f"{torch.allclose(embs[0], embs[1])} (should be True)")
    print(f"    emb(t=100) == emb(t=500) : "
          f"{torch.allclose(embs[0], embs[2])} (should be False)")

    print("\n" + "=" * 55)
    print("MODEL SUMMARY (torchinfo)")
    print("=" * 55)
    try:
        summary(model,
                input_data=[x_t, t],
                col_names=["input_size", "output_size", "num_params"],
                depth=3,
                verbose=1)
    except Exception:
        print("  (torchinfo not installed — run: pip install torchinfo)")
        print(f"  Total parameters: {n_params:,}")

    return model

def plot_sinusoidal_embeddings():
    
    import matplotlib.pyplot as plt

    sin_emb = SinusoidalPositionEmbedding(base_dim=128).to(device)
    t_range = torch.arange(0, 1000, 10, device=device)   

    with torch.no_grad():
        embs = sin_emb(t_range).cpu().numpy()            

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    fig.suptitle("Sinusoidal Timestep Embeddings", fontsize=12, fontweight="bold")

    im = axes[0].imshow(embs.T, aspect="auto", cmap="RdBu",
                         origin="lower", vmin=-1, vmax=1)
    axes[0].set_title("Embedding heatmap\n(rows=frequency dims, cols=timestep)")
    axes[0].set_xlabel("Timestep (×10)")
    axes[0].set_ylabel("Embedding dimension")
    plt.colorbar(im, ax=axes[0])

    for dim_idx, label in zip([0, 16, 64, 127], ["dim 0", "dim 16", "dim 64", "dim 127"]):
        axes[1].plot(t_range.cpu().numpy(), embs[:, dim_idx], lw=1.2, label=label)
    axes[1].set_title("Selected embedding dimensions vs timestep")
    axes[1].set_xlabel("Timestep t")
    axes[1].set_ylabel("Embedding value")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("sinusoidal_embeddings.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\n  Plot saved: sinusoidal_embeddings.png")

if __name__ == "__main__":
    model = verify_architecture()
    plot_sinusoidal_embeddings()

    print("\n" + "=" * 55)
    print("UNET1D COMPLETE — What to import in training script")
    print("=" * 55)
    