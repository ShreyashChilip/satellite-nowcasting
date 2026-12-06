"""
INSAT‑3DR / 3DS – Inference & Metric Script
-------------------------------------------
 • loads a trained UNet checkpoint
 • scans .h5 files, builds (T_in)→(T_out) sequences
 • runs inference batch‑wise
 • computes L1, SSIM, PSNR
 • saves side‑by‑side comparison PNGs for first N samples
"""

import re, datetime as dt, argparse, math
from pathlib import Path
import random, numpy as np
import h5py, matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr

import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# --------------------- CLI ---------------------
CLI = argparse.ArgumentParser()
CLI.add_argument("--model", default="ckpt.pt", help="checkpoint file")
CLI.add_argument("--t_in", type=int, default=4)
CLI.add_argument("--t_out", type=int, default=1)
CLI.add_argument("--patch", type=int, default=256)
CLI.add_argument("--batch", type=int, default=4)
CLI.add_argument("--num",   type=int, default=32, help="max # sequences to test")
CLI.add_argument("--save_examples", type=int, default=5, help="# examples to plot")
args = CLI.parse_args()

# ---------------- Locate & sort files ----------
ROOT = Path(__file__).parent
_pat  = re.compile(r'(\d{2})([A-Z]{3})(\d{4})_(\d{4})')
def parse_time(fn): d,m,y,hm=_pat.search(fn.name).groups(); return dt.datetime.strptime(f"{d}{m}{y}{hm}", "%d%b%Y%H%M")
files = sorted(ROOT.glob("*.h5"), key=parse_time)
assert files, "No .h5 files found!"

# ------------- Normalisation helpers ----------
def norm_vis(x): return (x*2.0)-1.0
def norm_bt(x):  return (x-260.0)/80.0
def denorm_bt(x): return (x*80.0)+260.0
def denorm_vis(x): return (x+1.0)/2.0       # back to 0‑1

# ------------- Dataset ------------------------
class InsatSeq(Dataset):
    def __init__(self, file_list, crop=256, t_in=4, t_out=1, limit=None):
        self.f=file_list[:limit] if limit else file_list
        self.crop=crop; self.t_in=t_in; self.t_out=t_out
    def __len__(self): return len(self.f)-(self.t_in+self.t_out)+1
    def __getitem__(self, idx):
        seq=self.f[idx:idx+self.t_in+self.t_out]
        frames=[]
        for fn in seq:
            with h5py.File(fn,"r") as f:
                vis  = norm_vis(f["IMG_VIS"][0])
                wv   = norm_bt (f["IMG_WV"][0])
                tir  = norm_bt (f["IMG_TIR1"][0])
                frames.append(np.stack([vis,wv,tir]))
        tensor=np.stack(frames)  # (T,C,H,W)
        _,_,H,W=tensor.shape
        y=random.randint(0, H-args.patch); x=random.randint(0, W-args.patch)
        tensor=tensor[..., y:y+args.patch, x:x+args.patch]
        x_in  = tensor[:args.t_in]
        y_out = tensor[args.t_in:]
        return torch.from_numpy(x_in).float(), torch.from_numpy(y_out).float()

ds   = InsatSeq(files, crop=args.patch, t_in=args.t_in, t_out=args.t_out, limit=args.num+args.t_in+args.t_out)
dl   = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=0)

# ------------- UNet definition (must match train) --
class UNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU())
    def forward(self, x): return self.block(x)

class UNet(nn.Module):
    def __init__(self, C=3, T_in=4, base=32):
        super().__init__()
        self.enc1 = UNetBlock(C * T_in, base)
        self.pool = nn.MaxPool2d(2)
        self.enc2 = UNetBlock(base, base * 2)
        self.up   = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = UNetBlock(base * 2, base)
        self.out  = nn.Conv2d(base, C, 1)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B, T * C, H, W)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        d  = self.up(e2)
        d  = torch.cat([e1, d], dim=1)
        d  = self.dec1(d)
        return self.out(d)


# ------------- Load weights -------------------
device="cuda" if torch.cuda.is_available() else "cpu"
model=UNet(T_in=args.t_in).to(device)
model.load_state_dict(torch.load(args.model, map_location=device))
model.eval()
print(f"Loaded model '{args.model}' on {device}")

# ------------- Metrics accumulators ----------
tot_l1=tot_ssim=tot_psnr=0; n_pix=0
ex_saved=0

with torch.no_grad():
    for b,(xb,yb) in enumerate(dl):
        xb=xb.to(device)
        pred=model(xb).cpu()       # (B,C,H,W)
        target=yb.squeeze(1)       # (B,C,H,W)
        B=pred.size(0)
        # denormalise for metrics
        pred_np = np.stack([denorm_vis(pred[:,0]), denorm_bt(pred[:,1]), denorm_bt(pred[:,2])],axis=1)
        targ_np = np.stack([denorm_vis(target[:,0]), denorm_bt(target[:,1]), denorm_bt(target[:,2])],axis=1)

        # L1
        l1 = torch.abs(pred-target).mean().item()
        tot_l1 += l1*B

        # SSIM & PSNR per‑image/chan
        for i in range(B):
            for c in range(3):
                tot_ssim += ssim(pred_np[i,c], targ_np[i,c], data_range=np.ptp(pred_np[i,c]))
                tot_psnr += psnr(pred_np[i,c], targ_np[i,c], data_range=np.ptp(pred_np[i,c]))
        n_pix += B*3

        # save some example images
        if ex_saved < args.save_examples:
            fn = f"example_{ex_saved}.png"
            plt.figure(figsize=(8,4))
            names=['VIS','WV','TIR1']
            for c in range(3):
                plt.subplot(2,3,c+1); plt.title(f"GT {names[c]}");   plt.imshow(targ_np[0,c], cmap='gray'); plt.axis('off')
                plt.subplot(2,3,c+4); plt.title(f"Pred {names[c]}"); plt.imshow(pred_np[0,c], cmap='gray'); plt.axis('off')
            plt.tight_layout(); plt.savefig(fn); plt.close()
            print("Saved", fn)
            ex_saved += 1

# ------------- Final report ------------------
mean_l1   = tot_l1 / len(ds)
mean_ssim = tot_ssim / n_pix
mean_psnr = tot_psnr / n_pix
print("\n===== EVALUATION RESULTS =====")
print(f"Samples tested      : {len(ds)} sequences")
print(f"Mean L1 (Kelvin)    : {mean_l1:.3f}")
print(f"Mean SSIM           : {mean_ssim:.3f}")
print(f"Mean PSNR (dB)      : {mean_psnr:.2f}")
print("Example PNGs saved  :", ex_saved)
