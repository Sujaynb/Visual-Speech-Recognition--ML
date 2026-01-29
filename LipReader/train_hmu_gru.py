"""
train_hmu_gru.py
------------------------------------------
Final GPU-accelerated HMU-GRU lip reading trainer + real-time inference.
Author: Sujay N B (LipReadingAssistant Project)
"""

import os, time, json, random, re, cv2
import numpy as np
from tqdm import tqdm
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

# ==================================
# CONFIGURATION
# ==================================
DATA_DIR = r"D:\Projects\LipReader\processed_dataset_gpu"
TRAIN_LIST = os.path.join(DATA_DIR, "train.txt")
VAL_LIST = os.path.join(DATA_DIR, "val.txt")
TEST_LIST = os.path.join(DATA_DIR, "test.txt")

NUM_CLASSES = 54
BATCH_SIZE = 32
NUM_EPOCHS = 40
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
PIN_MEMORY = True
SEQ_LEN = 75
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_DIR = r"D:\Projects\LipReader\checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)
torch.manual_seed(42)

# ==================================
# FRAME ENCODER (CNN)
# ==================================
class FrameEncoder(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.fc = nn.Linear(64, out_dim)

    def forward(self, x):
        x = self.net(x).view(x.size(0), -1)
        return self.fc(x)

# ==================================
# HMU-GRU MODEL
# ==================================
class HMU_GRU(nn.Module):
    def __init__(self, feature_dim=256, short_hidden=256, long_hidden=256,
                 long_scale_window=5, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        self.encoder = FrameEncoder(out_dim=feature_dim)
        self.short_gru = nn.GRU(feature_dim, short_hidden, batch_first=True)
        self.long_gru = nn.GRU(feature_dim, long_hidden, batch_first=True)
        self.long_scale_window = long_scale_window
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(short_hidden + long_hidden, 256),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        feats = self.encoder(x.view(B*T, C, H, W)).view(B, T, -1)
        short_out, sh = self.short_gru(feats)
        sh = sh.squeeze(0)
        ws = self.long_scale_window
        nwin = max(1, T // ws)
        w = feats[:, :nwin*ws, :].view(B, nwin, ws, -1).mean(dim=2)
        long_out, lh = self.long_gru(w)
        lh = lh.squeeze(0)
        h = torch.cat([sh, lh], dim=1)
        return self.fc(self.dropout(h))

# ==================================
# DATASET
# ==================================
class NPYVideoDataset(Dataset):
    def __init__(self, list_path):
        with open(list_path) as f:
            self.paths = [l.strip() for l in f if l.strip()]

    def __len__(self): return len(self.paths)

    def parse_label(self, path):
        base = os.path.basename(path)
        parts = base.split("_")
        if len(parts) >= 3 and parts[1].isdigit(): return int(parts[1])
        m = re.search(r'(\d+)\.npy$', base)
        if m: return int(m.group(1))
        raise ValueError(f"Label parse error: {path}")

    def __getitem__(self, i):
        arr = np.load(self.paths[i]).astype(np.float32)
        return torch.from_numpy(arr), self.parse_label(self.paths[i])

# ==================================
# UTILS
# ==================================
def accuracy_top1(logits, labels):
    _, preds = logits.max(1)
    return (preds == labels).float().mean().item()

def save_ckpt(model, opt, scaler, epoch, acc):
    path = os.path.join(SAVE_DIR, f"hmu_gru_best.pth")
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "opt_state": opt.state_dict(),
        "scaler": scaler.state_dict(),
        "val_acc": acc
    }, path)
    print(f"💾 Best model saved: {path}")

# ==================================
# TRAIN / VALIDATION
# ==================================
def run_epoch(model, loader, opt, crit, scaler=None, train=False):
    model.train() if train else model.eval()
    total_loss, total_acc, n = 0, 0, 0
    pbar = tqdm(loader, desc="Train" if train else "Val")
    for x, y in pbar:
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            with autocast(enabled=scaler is not None):
                logits = model(x)
                loss = crit(logits, y)
            if train:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
        acc = accuracy_top1(logits, y)
        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc += acc * bs
        n += bs
        pbar.set_postfix(loss=total_loss/n, acc=total_acc/n)
    return total_loss/n, total_acc/n

# ==================================
# TRAINING LOOP
# ==================================
def train_model():
    train_ds = NPYVideoDataset(TRAIN_LIST)
    val_ds = NPYVideoDataset(VAL_LIST)
    train_dl = DataLoader(train_ds, BATCH_SIZE, True, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    val_dl = DataLoader(val_ds, BATCH_SIZE, False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    model = HMU_GRU().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.CrossEntropyLoss()
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'max', patience=3)
    scaler = GradScaler()
    best = 0

    for e in range(1, NUM_EPOCHS+1):
        tl, ta = run_epoch(model, train_dl, opt, crit, scaler, True)
        vl, va = run_epoch(model, val_dl, opt, crit)
        sched.step(va)
        print(f"Epoch {e}/{NUM_EPOCHS} | TrainAcc {ta:.4f} | ValAcc {va:.4f}")
        if va > best:
            best = va
            save_ckpt(model, opt, scaler, e, va)

# ==================================
# REAL-TIME INFERENCE
# ==================================
def preprocess_frames(frames, seq_len=SEQ_LEN):
    arrs = []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        r = cv2.resize(g, (64,64))
        arrs.append(r.astype(np.float32)/255.0)
    if len(arrs) < seq_len:
        arrs += [np.zeros((64,64), np.float32)]*(seq_len-len(arrs))
    arrs = arrs[:seq_len]
    t = torch.from_numpy(np.stack(arrs)[None, :, None, :, :]).to(DEVICE)
    return t

def open_camera():
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        print("⚠️ Internal camera not found. Trying external...")
        cam = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not cam.isOpened():
        raise RuntimeError("❌ No camera accessible.")
    return cam

def realtime_infer(ckpt_path):
    print(f"🔍 Loading model from {ckpt_path}")
    model = HMU_GRU().to(DEVICE)
    ck = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ck["model_state"])
    model.eval()
    cap = open_camera()
    print("✅ Camera ready. Press 'q' to exit.")
    frames = []
    prev = time.time(); fps = 0
    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret: break
            frames.append(frame)
            now = time.time(); fps = 1/(now-prev); prev = now
            disp = frame.copy()
            cv2.putText(disp, f"FPS:{fps:.1f}", (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
            if len(frames)>=25:
                tensor = preprocess_frames(frames)
                with autocast():
                    logits = model(tensor)
                    probs = F.softmax(logits,1)[0].cpu().numpy()
                idx, conf = probs.argmax(), probs.max()
                cv2.putText(disp, f"Pred:{idx} ({conf*100:.1f}%)", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0),2)
                frames=[]
            cv2.imshow("LipReader - Live", disp)
            if cv2.waitKey(1)&0xFF==ord('q'): break
    cap.release(); cv2.destroyAllWindows(); print("🟢 Inference ended.")

# ==================================
# MAIN
# ==================================
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--infer", type=str, default="")
    a = p.parse_args()
    if a.train:
        train_model()
    elif a.infer:
        realtime_infer(a.infer)
    else:
        print("Use --train or --infer <path>")
