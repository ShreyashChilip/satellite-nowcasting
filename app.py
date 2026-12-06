from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, StreamingResponse
import torch, torch.nn as nn
import numpy as np
import io
from PIL import Image
import matplotlib.pyplot as plt
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="INSAT Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Or specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------ Model Definition ------------------
class UNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU()
        )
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

# ------------------ Load Model ------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
T_IN = 4   # must match training
C = 3
model = UNet(C=C, T_in=T_IN).to(device)
model.load_state_dict(torch.load("ckpt.pt", map_location=device))
model.eval()

def preprocess(images: list[UploadFile]):
    """Convert uploaded PNG/JPGs to normalized tensors"""
    frames = []
    for img_file in images:
        img = Image.open(io.BytesIO(img_file.file.read())).convert("L")  # grayscale
        arr = np.array(img, dtype=np.float32) / 255.0                    # normalize 0–1
        arr = (arr * 2.0) - 1.0                                          # → –1..+1
        frames.append(arr)
    tensor = np.stack(frames)  # (T,H,W)
    tensor = np.expand_dims(tensor, 1)  # (T,1,H,W)
    return torch.from_numpy(tensor).float()

@app.post("/predict/")
async def predict(files: list[UploadFile] = File(...)):
    # Expect T_IN * C input frames + C ground truth bands
    expected = T_IN * C + C
    if len(files) != expected:
        return JSONResponse(
            {"error": f"Expected {T_IN}×{C} input + {C} GT = {expected} images"},
            status_code=400,
        )
    try:
        # --- Prepare input sequence ---
        seq = []
        for t in range(T_IN):
            ch_start = t * C
            ch_imgs = files[ch_start:ch_start+C]
            ch_tensors = [preprocess([img])[0,0] for img in ch_imgs]  # each (H,W)
            seq.append(np.stack(ch_tensors))  # (C,H,W)
        seq = np.stack(seq)                   # (T,C,H,W)
        xb = torch.from_numpy(seq).unsqueeze(0).to(device)  # (1,T,C,H,W)

        # --- Prepare ground truth ---
        gt_imgs = files[T_IN*C:T_IN*C+C]
        gt_tensors = [preprocess([img])[0,0] for img in gt_imgs]  # each (H,W)
        gt = np.stack(gt_tensors)  # (C,H,W)

        with torch.no_grad():
            pred = model(xb).cpu().numpy()[0]  # (C,H,W)

        # --- Denormalize ---
        pred_vis = (pred[0] + 1.0) / 2.0
        pred_wv  = (pred[1] * 80.0) + 260.0
        pred_tir = (pred[2] * 80.0) + 260.0

        gt_vis = (gt[0] + 1.0) / 2.0
        gt_wv  = (gt[1] * 80.0) + 260.0
        gt_tir = (gt[2] * 80.0) + 260.0

        # --- Plot comparison ---
        names = ['VIS', 'WV', 'TIR1']
        fig, axs = plt.subplots(2, 3, figsize=(8, 4))
        for c in range(3):
            axs[0, c].imshow(gt[[0,1,2][c]], cmap='gray')
            axs[0, c].set_title(f"GT {names[c]}")
            axs[0, c].axis('off')
            axs[1, c].imshow(pred[[0,1,2][c]], cmap='gray')
            axs[1, c].set_title(f"Pred {names[c]}")
            axs[1, c].axis('off')
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png")
        buf.seek(0)
        plt.close(fig)

        return StreamingResponse(buf, media_type="image/png")
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
