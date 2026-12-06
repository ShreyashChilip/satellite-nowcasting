import re, datetime as dt, random, argparse, json, math
from pathlib import Path
import h5py, numpy as np, matplotlib.pyplot as plt
from tqdm import tqdm
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from skimage.metrics import structural_similarity as ssim

# --------------------------------------------------
# CLI
# --------------------------------------------------
p = argparse.ArgumentParser()
p.add_argument("--t_in", type=int, default=4, help="past frames")
p.add_argument("--t_out", type=int, default=1, help="future frames")
p.add_argument("--patch", type=int, default=256)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--val_frac", type=float, default=0.1)
p.add_argument("--save", default="ckpt.pt")
opt = p.parse_args()

# --------------------------------------------------
# Locate & sort HDF5 files
# --------------------------------------------------
ROOT = Path(__file__).parent
_pat  = re.compile(r'(\d{2})([A-Z]{3})(\d{4})_(\d{4})')

def parse_time(fn):                      # DDMMMYYYY_HHMM → datetime
    d, m, y, hm = _pat.search(fn.name).groups()
    return dt.datetime.strptime(f"{d}{m}{y}{hm}", "%d%b%Y%H%M")

files = sorted(ROOT.glob("*.h5"), key=parse_time)
assert files, "No .h5 files!"

print(f"Found {len(files)} HDF5 files")

# --------------------------------------------------
# Normalisation helpers
# --------------------------------------------------
def norm_vis(x):   return (x * 2.0) - 1.0            # 0‑1 → –1…+1
def norm_bt(x):    return (x - 260.0) / 80.0         # Kelvin → –1…+1

# --------------------------------------------------
# Dataset
# --------------------------------------------------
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
        x_in  = tensor[:self.t_in]
        y_out = tensor[self.t_in:]
        return torch.from_numpy(x_in).float(), torch.from_numpy(y_out).float()

full_ds   = InsatSeq(files, crop=opt.patch, t_in=opt.t_in, t_out=opt.t_out)
val_len   = int(len(full_ds)*opt.val_frac)
train_ds, val_ds = random_split(full_ds, [len(full_ds)-val_len, val_len])
train_dl  = DataLoader(train_ds, batch_size=opt.batch, shuffle=True, num_workers=0)
val_dl    = DataLoader(val_ds,   batch_size=opt.batch, shuffle=False, num_workers=0)

# --------------------------------------------------
# Simple UNet (better than TinyCNN)
# --------------------------------------------------
class UNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(out_ch, out_ch,3, padding=1), nn.ReLU())
    def forward(self,x): return self.block(x)

class UNet(nn.Module):
    def __init__(self, C=3, T_in=4, base=32):
        super().__init__()
        self.enc1 = UNetBlock(C*T_in, base)
        self.enc2 = UNetBlock(base, base*2)
        self.pool = nn.MaxPool2d(2)
        self.dec1 = UNetBlock(base*2, base)
        self.up   = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.out  = nn.Conv2d(base, C, 1)

    def forward(self, x):                  # x: (B,T,C,H,W)
        B,T,C,H,W = x.shape
        x = x.view(B, T*C, H, W)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        d  = self.up(e2)
        d  = torch.cat([e1, d], dim=1)
        d  = self.dec1(d)
        return self.out(d)

device = "cuda" if torch.cuda.is_available() else "cpu"
model  = UNet().to(device)
optm   = torch.optim.AdamW(model.parameters(), lr=opt.lr)
l1     = nn.L1Loss()

# --------------------------------------------------
# Training helpers
# --------------------------------------------------
def batch_ssim(pred, tgt):
    # compute mean SSIM over batch, channel‑wise (CPU)
    p = pred.detach().cpu().numpy()
    t = tgt.detach().cpu().numpy()
    s = [ssim(p[i,c], t[i,c], data_range=2.0) for i in range(p.shape[0]) for c in range(3)]
    return float(np.mean(s))

best_loss = math.inf
for epoch in range(opt.epochs):
    model.train()
    tloss = 0
    for xb, yb in tqdm(train_dl, desc=f"Train {epoch+1}/{opt.epochs}"):
        xb, yb = xb.to(device), yb.squeeze(1).to(device)
        pred = model(xb)
        loss = l1(pred, yb)
        optm.zero_grad(); loss.backward(); optm.step()
        tloss += loss.item()*xb.size(0)
    tloss /= len(train_ds)

    # ----------------- validation -----------------
    model.eval()
    vloss, vssim = 0, 0
    with torch.no_grad():
        for xb, yb in val_dl:
            xb, yb = xb.to(device), yb.squeeze(1).to(device)
            pred = model(xb)
            vloss += l1(pred, yb).item()*xb.size(0)
            vssim += batch_ssim(pred, yb)*xb.size(0)
    vloss /= len(val_ds)
    vssim /= len(val_ds)

    print(f"Epoch {epoch+1}: train L1={tloss:.3f} | val L1={vloss:.3f} | val SSIM={vssim:.3f}")

    # save best
    if vloss < best_loss:
        best_loss = vloss
        torch.save(model.state_dict(), opt.save)
        print(f"  ✔ saved best model to {opt.save}")

print("✨ Training finished. Best val L1:", best_loss)
