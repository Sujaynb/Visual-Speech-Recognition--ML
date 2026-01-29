"""
train_hmu_gru_v2.py
----------------------------------------------------------
Final version (Option 1):
ResNet18 + HMU-GRU hybrid for grayscale lip crops.
Automatically supports both label map formats.
"""

import os, json, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import numpy as np
from tqdm import tqdm
import argparse

# =====================================================
# CONFIG
# =====================================================
DATA_DIR = r"D:\Projects\LipReader\processed_lips_gpu"
CHECKPOINT_DIR = r"D:\Projects\LipReader\checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🧠 Using device: {device}")

# =====================================================
# DATASET
# =====================================================
class LipDataset(Dataset):
    def __init__(self, data_dir, label_map):
        self.files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".npy")]
        self.labels = [int(f.split("_")[-1].split(".")[0]) for f in os.listdir(data_dir) if f.endswith(".npy")]
        self.label_map = label_map

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        x = np.load(self.files[idx])       # [T,1,64,64]
        y = self.labels[idx]
        x = torch.tensor(x, dtype=torch.float32)
        return x, torch.tensor(y, dtype=torch.long)

# =====================================================
# MODEL
# =====================================================
class HMUGRUModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        resnet = models.resnet18(weights=None)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])  # remove fc
        self.gru = nn.GRU(512, 256, num_layers=2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):  # x: [B,T,1,64,64]
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        if C == 1:                   # <-- Option 1 fix
            x = x.repeat(1, 3, 1, 1)  # grayscale → RGB (3-channel)
        feats = self.feature_extractor(x).view(B, T, -1)
        out, _ = self.gru(feats)
        out = self.fc(out[:, -1, :])  # last time-step
        return out

# =====================================================
# UTILS
# =====================================================
def load_metadata():
    meta_path = os.path.join(DATA_DIR, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"metadata.json not found in {DATA_DIR}")
    with open(meta_path, "r") as f: meta = json.load(f)
    label_map = meta.get("label_map", {})
    if all(isinstance(k, str) and not k.isdigit() for k in label_map.keys()):
        label_map = {v: k for k, v in label_map.items()}
    elif all(isinstance(k, str) and k.isdigit() for k in label_map.keys()):
        label_map = {int(k): v for k, v in label_map.items()}
    return meta, label_map

# =====================================================
# TRAIN / EVAL
# =====================================================
def train_epoch(model, loader, criterion, optimizer):
    model.train(); total_loss=correct=total=0
    for x,y in tqdm(loader, desc="Train", leave=False):
        x,y=x.to(device),y.to(device)
        optimizer.zero_grad()
        out=model(x)
        loss=criterion(out,y); loss.backward(); optimizer.step()
        total_loss+=loss.item()
        _,pred=torch.max(out,1)
        correct+=(pred==y).sum().item(); total+=y.size(0)
    return correct/total, total_loss/len(loader)

def eval_epoch(model, loader, criterion, desc="Val"):
    model.eval(); total_loss=correct=total=0
    with torch.no_grad():
        for x,y in tqdm(loader, desc=desc, leave=False):
            x,y=x.to(device),y.to(device)
            out=model(x); loss=criterion(out,y)
            total_loss+=loss.item()
            _,pred=torch.max(out,1)
            correct+=(pred==y).sum().item(); total+=y.size(0)
    return correct/total, total_loss/len(loader)

# =====================================================
# MAIN
# =====================================================
def main(args):
    meta,label_map=load_metadata()
    num_classes=len(label_map)
    print(f"📊 Loaded metadata with {num_classes} classes.")

    dataset=LipDataset(DATA_DIR,label_map)
    total=len(dataset)
    train_len=int(0.8*total); val_len=int(0.1*total); test_len=total-train_len-val_len
    train_set,val_set,test_set=torch.utils.data.random_split(dataset,[train_len,val_len,test_len])

    train_loader=DataLoader(train_set,batch_size=8,shuffle=True)
    val_loader=DataLoader(val_set,batch_size=8,shuffle=False)
    test_loader=DataLoader(test_set,batch_size=8,shuffle=False)

    model=HMUGRUModel(num_classes).to(device)
    criterion=nn.CrossEntropyLoss()
    optimizer=optim.Adam(model.parameters(),lr=1e-4)

    if args.train:
        best_val=0
        for epoch in range(1,41):
            train_acc,train_loss=train_epoch(model,train_loader,criterion,optimizer)
            val_acc,val_loss=eval_epoch(model,val_loader,criterion,desc="Val")
            print(f"Epoch {epoch}/40 | TrainAcc {train_acc:.4f} | ValAcc {val_acc:.4f}")
            if val_acc>best_val:
                best_val=val_acc
                torch.save(model.state_dict(),os.path.join(CHECKPOINT_DIR,"hmu_gru_best.pth"))
        print("✅ Training complete! Best Val Acc:",best_val)

    if args.infer:
        model.load_state_dict(torch.load(args.infer,map_location=device))
        model.eval(); print("✅ Model loaded for inference.")

# =====================================================
# ENTRY
# =====================================================
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--infer",type=str,default=None)
    args=parser.parse_args()
    main(args)
