# diffusion_insat.py
import re, datetime as dt, random, argparse, json, math
from pathlib import Path
import h5py, numpy as np, matplotlib.pyplot as plt
from tqdm import tqdm
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from skimage.metrics import structural_similarity as ssim

# -------------------------
# CLI
# -------------------------
p = argparse.ArgumentParser()
p.add_argument("--t_in", type=int, default=4, help="past frames")
p.add_argument("--t_out", type=int, default=1, help="future frames")
p.add_argument("--patch", type=int, default=256)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--val_frac", type=float, default=0.1)
p.add_argument("--save", default="ddpm_ckpt.pt")
p.add_argument("--timesteps", type=int, default=1000, help="diffusion timesteps (T)")
p.add_argument("--beta_start", type=float, default=1e-4)
p.add_argument("--beta_end", type=float, default=0.02)
p.add_argument("--device", default=None)
opt = p.parse_args()

# -------------------------
# Files & parsing
# -------------------------
ROOT = Path(__file__).parent
_pat  = re.compile(r'(\d{2})([A-Z]{3})(\d{4})_(\d{4})')

def parse_time(fn):                      # DDMMMYYYY_HHMM → datetime
    d, m, y, hm = _pat.search(fn.name).groups()
    return dt.datetime.strptime(f"{d}{m}{y}{hm}", "%d%b%Y%H%M")

files = sorted(ROOT.glob("*.h5"), key=parse_time)
assert files, "No .h5 files!"

print(f"Found {len(files)} HDF5 files")

# -------------------------
# Normalisation helpers
# -------------------------
def norm_vis(x):   return (x * 2.0) - 1.0            # 0-1 → –1…+1
def norm_bt(x):    return (x - 260.0) / 80.0         # Kelvin → –1…+1

# -------------------------
# Dataset (same approach as yours)
# -------------------------
class InsatSeq(Dataset):
    def __init__(self, file_list, crop=256, t_in=4, t_out=1):
        self.f, self.crop, self.t_in, self.t_out = file_list, crop, t_in, t_out

    def __len__(self):
        return len(self.f) - (self.t_in + self.t_out) + 1

    def __getitem__(self, idx):
        seq = self.f[idx: idx+self.t_in+self.t_out]
        frames = []
        for fn in seq:
            with h5py.File(fn, "r") as f:
                vis  = norm_vis(f["IMG_VIS"][0])
                wv   = norm_bt (f["IMG_WV"] [0])
                tir1 = norm_bt (f["IMG_TIR1"][0])
                frames.append(np.stack([vis, wv, tir1]))
        tensor = np.stack(frames)                       # (T,C,H,W)
        _, _, H, W = tensor.shape
        y = random.randint(0, H - self.crop)
        x = random.randint(0, W - self.crop)
        tensor = tensor[..., y:y+opt.patch, x:x+opt.patch]
        x_in  = tensor[:self.t_in]      # (t_in, C, H, W)
        y_out = tensor[self.t_in:]      # (t_out, C, H, W)
        # convert to float32 and torch later
        return torch.from_numpy(x_in).float(), torch.from_numpy(y_out).float()

full_ds   = InsatSeq(files, crop=opt.patch, t_in=opt.t_in, t_out=opt.t_out)
val_len   = int(len(full_ds)*opt.val_frac)
train_ds, val_ds = random_split(full_ds, [len(full_ds)-val_len, val_len])
train_dl  = DataLoader(train_ds, batch_size=opt.batch, shuffle=True, num_workers=0, drop_last=True)
val_dl    = DataLoader(val_ds,   batch_size=opt.batch, shuffle=False, num_workers=0)

# -------------------------
# Diffusion schedule helpers
# -------------------------
def make_beta_schedule(T, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, T)

def get_alphas(betas):
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]])
    return alphas, alphas_cumprod, alphas_cumprod_prev

# -------------------------
# Time embedding (sinusoidal)
# -------------------------
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, timesteps):
        # timesteps: (B,)
        device = timesteps.device
        half = self.dim // 2
        emb = torch.log(torch.tensor(10000.0)) / (half - 1)
        emb = torch.exp(torch.arange(half, device=device) * -emb)
        emb = timesteps[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.dim % 2 == 1:  # zero pad
            emb = torch.cat([emb, torch.zeros(timesteps.shape[0], 1, device=device)], dim=-1)
        return emb  # (B, dim)

# -------------------------
# Small conditional UNet (predicts noise). Condition via channel concat.
# -------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim=None):
        super().__init__()
        layers = []
        layers.append(nn.Conv2d(in_ch, out_ch, 3, padding=1))
        layers.append(nn.GroupNorm(8, out_ch))
        layers.append(nn.SiLU())
        layers.append(nn.Conv2d(out_ch, out_ch, 3, padding=1))
        layers.append(nn.GroupNorm(8, out_ch))
        layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)
        if time_emb_dim is not None:
            self.time_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, out_ch)
            )
        else:
            self.time_mlp = None

    def forward(self, x, t_emb=None):
        h = self.net(x)
        if self.time_mlp is not None and t_emb is not None:
            # add time embedding (broadcasted)
            te = self.time_mlp(t_emb)[:, :, None, None]
            h = h + te
        return h

class SimpleUNet(nn.Module):
    def __init__(self, C=3, T_in=4, T_out=1, base=64, time_emb_dim=128):
        super().__init__()
        self.C = C
        self.T_in = T_in
        self.T_out = T_out
        cond_ch = C * T_in
        target_ch = C * T_out
        in_ch = cond_ch + target_ch  # model input: noisy target concat condition
        self.time_embed = nn.Sequential(SinusoidalPosEmb(time_emb_dim), nn.Linear(time_emb_dim, time_emb_dim), nn.SiLU())

        self.enc1 = ConvBlock(in_ch, base, time_emb_dim)
        self.enc2 = ConvBlock(base, base*2, time_emb_dim)
        self.enc3 = ConvBlock(base*2, base*4, time_emb_dim)

        self.down = nn.AvgPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='nearest')

        self.dec3 = ConvBlock(base*6, base*2, time_emb_dim)
        self.dec2 = ConvBlock(base*3, base, time_emb_dim)
        self.dec1 = ConvBlock(base, base, time_emb_dim)

        self.out = nn.Conv2d(base, target_ch, 1)

    def forward(self, noisy_target, cond, t):
        """
        noisy_target: (B, C*T_out, H, W)
        cond: (B, C*T_in, H, W)
        t: (B,) timesteps
        """
        # combine inputs channelwise
        x = torch.cat([cond, noisy_target], dim=1)
        t_emb = self.time_embed(t)

        e1 = self.enc1(x, t_emb)          # base
        e2 = self.enc2(self.down(e1), t_emb)
        e3 = self.enc3(self.down(e2), t_emb)

        d3 = self.up(e3)
        d3 = torch.cat([d3, e2], dim=1)
        d3 = self.dec3(d3, t_emb)

        d2 = self.up(d3)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.dec2(d2, t_emb)

        out = self.out(self.dec1(d2, t_emb))
        return out  # predicted noise for target (B, C*T_out, H, W)

# -------------------------
# Device, model, optimizer
# -------------------------
device = opt.device if opt.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleUNet(C=3, T_in=opt.t_in, T_out=opt.t_out, base=64).to(device)
optm = torch.optim.AdamW(model.parameters(), lr=opt.lr)
mse = nn.MSELoss()

# -------------------------
# Prepare diffusion constants (on CPU, move to device when used)
# -------------------------
T = opt.timesteps
betas = make_beta_schedule(T, beta_start=opt.beta_start, beta_end=opt.beta_end).to(device)  # (T,)
alphas, alphas_cumprod, alphas_cumprod_prev = get_alphas(betas)
alphas = alphas.to(device)
alphas_cumprod = alphas_cumprod.to(device)

sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)  # used for sampling

# helper to sample q(x_t | x_0)
def q_sample(x_start, t, noise=None):
    """
    x_start: (B, C, H, W) in [-1,1]
    t: tensor (B,) in [0, T-1]
    """
    if noise is None:
        noise = torch.randn_like(x_start)
    sqrt_acp = sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_omacp = sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    return sqrt_acp * x_start + sqrt_omacp * noise, noise

# -------------------------
# Loss that model optimizes: predict noise
# -------------------------
def p_losses(model, x_start, cond, t):
    """
    x_start: (B, C*T_out, H, W) target clean
    cond: (B, C*T_in, H, W) conditioning
    t: (B,) timesteps
    """
    # sample noise and produce noisy version x_t
    noise = torch.randn_like(x_start)
    x_t, true_noise = q_sample(x_start, t, noise=noise)
    # model predicts noise
    pred_noise = model(x_t, cond, t)
    loss = mse(pred_noise, true_noise)
    return loss, pred_noise, true_noise

# -------------------------
# Utility: compute SSIM (batch)
# -------------------------
def batch_ssim(pred, tgt):
    p = pred.detach().cpu().numpy()
    t = tgt.detach().cpu().numpy()
    s = []
    for i in range(p.shape[0]):
        for c in range(p.shape[1]):
            s.append(ssim(p[i,c], t[i,c], data_range=2.0))
    return float(np.mean(s))

# -------------------------
# Training loop
# -------------------------
best_loss = math.inf
for epoch in range(opt.epochs):
    model.train()
    tloss = 0.0
    it = 0
    for xb, yb in tqdm(train_dl, desc=f"Train {epoch+1}/{opt.epochs}"):
        # xb: (B, t_in, C, H, W), yb: (B, t_out, C, H, W)
        xb = xb.to(device)   # (B, T_in, C, H, W)
        yb = yb.to(device)   # (B, T_out, C, H, W)
        B, T_in, C, H, W = xb.shape
        _, T_out, _, _, _ = yb.shape

        # reshape condition and target channels to (B, C*T, H, W)
        cond = xb.permute(0,1,2,3,4).reshape(B, T_in*C, H, W)
        x_start = yb.permute(0,1,2,3,4).reshape(B, T_out*C, H, W)

        t = torch.randint(0, T, (B,), device=device).long()
        loss, _, _ = p_losses(model, x_start, cond, t)

        optm.zero_grad()
        loss.backward()
        optm.step()

        tloss += loss.item()*B
        it += B

    tloss = tloss / len(train_dl.dataset)
    # ----------------- validation -----------------
    model.eval()
    vloss = 0.0
    vssim = 0.0
    with torch.no_grad():
        for xb, yb in val_dl:
            xb = xb.to(device)
            yb = yb.to(device)
            B, T_in, C, H, W = xb.shape
            cond = xb.reshape(B, T_in*C, H, W)
            x_start = yb.reshape(B, opt.t_out*C, H, W)

            # evaluate loss at random t (like training)
            t = torch.randint(0, T, (B,), device=device).long()
            loss, pred_noise, true_noise = p_losses(model, x_start, cond, t)
            vloss += loss.item()*B

            # For SSIM we also run a short sampling (one-step denoise) for rough measure:
            # We'll perform a full sampling to reconstruct final frame(s) for SSIM comparison.
            # Full sampling (DDPM ancestral) for batch (may be slower).
            # We'll compute sample for this batch and compare to x_start
            # Sampling:
            x = torch.randn_like(x_start).to(device)
            for time_step in reversed(range(T)):
                t_step = torch.full((B,), time_step, device=device, dtype=torch.long)
                pred_noise = model(x, cond, t_step)
                beta_t = betas[t_step].view(-1,1,1,1)
                alpha_t = alphas[t_step].view(-1,1,1,1)
                alpha_cumprod_t = alphas_cumprod[t_step].view(-1,1,1,1)
                alpha_cumprod_prev_t = alphas_cumprod_prev[t_step].view(-1,1,1,1)
                posterior_variance_t = posterior_variance[time_step].view(-1,1,1,1)
                # predict x0
                x0_pred = (x - torch.sqrt(1 - alpha_cumprod_t) * pred_noise) / torch.sqrt(alpha_cumprod_t)
                # compute mean of p(x_{t-1} | x_t)
                if time_step > 0:
                    posterior_mean = (
                        (torch.sqrt(alpha_cumprod_prev_t) * beta_t / (1.0 - alpha_cumprod_t)) * x0_pred
                        + (torch.sqrt(alpha_t) * (1.0 - alpha_cumprod_prev_t) / (1.0 - alpha_cumprod_t)) * x
                    )
                    noise = torch.randn_like(x) * torch.sqrt(posterior_variance_t)
                    x = posterior_mean + noise
                else:
                    posterior_mean = (
                        (torch.sqrt(alpha_cumprod_prev_t) * beta_t / (1.0 - alpha_cumprod_t)) * x0_pred
                        + (torch.sqrt(alpha_t) * (1.0 - alpha_cumprod_prev_t) / (1.0 - alpha_cumprod_t)) * x
                    )
                    x = posterior_mean

            # now x ~ reconstructed x0
            recon = x  # (B, C*T_out, H, W)
            # reshape for ssim compute: (B, C*T_out, H, W) vs x_start
            vssim += batch_ssim(recon, x_start) * B

    vloss /= len(val_dl.dataset)
    vssim /= len(val_dl.dataset)
    print(f"Epoch {epoch+1}: train MSE={tloss:.6f} | val MSE={vloss:.6f} | val SSIM={vssim:.3f}")

    if vloss < best_loss:
        best_loss = vloss
        torch.save({
            "model": model.state_dict(),
            "optm": optm.state_dict(),
            "betas": betas.cpu(),
            "config": vars(opt)
        }, opt.save)
        print(f"  ✔ saved best model to {opt.save}")

print("✨ Training finished. Best val MSE:", best_loss)
