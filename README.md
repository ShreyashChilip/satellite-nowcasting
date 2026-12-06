# Satellite Nowcasting with Conditional Diffusion

An experimental short horizon satellite frame prediction project using INSAT-3DR/3DS imagery. This is the earlier September 2025 project snapshot; it is separate from the later diffusion experiments found in the same EDI folder.

## Problem and objectives

Satellite observations arrive as time ordered image sequences. This project explores predicting the next cloud field from recent observations, and compares a supervised U-Net baseline with a conditional denoising diffusion model.

## Features

- Reads time ordered INSAT Level-1C HDF5 files and forms temporal sequences.
- Uses three channels: VIS, WV, and TIR1. The default sequence uses four past frames to predict one future frame.
- Trains a supervised U-Net baseline (`script.py`) and a conditional DDPM variant (`script_ddpm.py`). Both use random spatial crops; the default patch size is 256 × 256.
- Evaluates the baseline with L1 error, SSIM, and PSNR (`test.py`). The DDPM training script reports validation loss and SSIM during training.
- Includes a FastAPI comparison endpoint (`app.py`) that returns a prediction-versus-ground-truth image when supplied a baseline checkpoint and the expected image sequence.

This is a research prototype. It does not include an operational satellite feed, trained weights, or a standalone DDPM inference command. No quantitative result is claimed here.

## Tech stack

Python, PyTorch, NumPy, h5py, scikit-image, Matplotlib, tqdm, FastAPI, Uvicorn, and Pillow.

## Architecture and workflow

```text
INSAT HDF5 sequence
        │ read VIS / WV / TIR1 and normalize
        ▼
Temporal windows + random 256×256 crops
        │
        ├── supervised U-Net ──► next-frame baseline
        │
        └── conditional DDPM ──► denoised next-frame prediction
                                  │
                                  ▼
                         validation / visual comparison
```

The supervised baseline concatenates the input frames and predicts the next three-channel frame. The diffusion script conditions noise prediction on the input sequence and learns to denoise the target frame. The API uses the baseline U-Net checkpoint (`ckpt.pt`), not the DDPM checkpoint.

## Data

The data is not included. Obtain INSAT-3DR/3DS Level-1C HDF5 files through an authorized source and follow that source's data terms. Place the files directly in the repository root for the current scripts. Filenames must contain a timestamp in the form `DDMMMYYYY_HHMM`, and each file must provide the `IMG_VIS`, `IMG_WV`, and `IMG_TIR1` datasets. HDF5 data is ignored by Git.

## Installation and setup

Use Python 3.10 or newer. Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install a PyTorch build suited to your CPU or CUDA environment if the default package selected by pip does not match your system.

## How to run

Train the supervised baseline (writes `ckpt.pt` by default):

```bash
python script.py --epochs 5 --save ckpt.pt
```

Evaluate the baseline and save up to five example plots:

```bash
python test.py --model ckpt.pt --save_examples 5
```

Train the conditional diffusion model (writes `ddpm_ckpt.pt` by default):

```bash
python script_ddpm.py --epochs 10 --save ddpm_ckpt.pt
```

The scripts expose options such as `--t_in`, `--t_out`, `--patch`, `--batch`, and `--device`; run a script with `--help` to see its arguments. Training requires the local HDF5 data and can be computationally intensive.

### Comparison API

After training the supervised baseline, start the API from the repository root:

```bash
python -m uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API reference. `POST /predict/` expects 15 grayscale image uploads: four time steps × three channels (VIS, WV, TIR1), followed by three ground truth channel images. It returns a PNG comparison. This endpoint is for comparing a prediction with a supplied target; it is not a live nowcast feed.

## Demo and screenshots

No screenshots or generated predictions are included. Run `test.py` after training to create local example comparisons.

## Contribution notes

The supplied project folder did not include Git history or contributor records, so the implementation is documented without attributing specific work to an individual.
