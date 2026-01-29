"""
check_model_infer.py
----------------------------------------------------------
Loads the trained HMU-GRU model and predicts the word
from one preprocessed lip clip (.npy file).
Robust to mixed-type label_map keys/values.
"""

import os
import torch
import numpy as np
import glob
import random
from train_hmu_gru_v2 import HMUGRUModel, load_metadata, device, CHECKPOINT_DIR

# =====================================================
# CONFIGURATION
# =====================================================
PROCESSED_DIR = r"D:\Projects\LipReader\processed_lips_gpu"
MODEL_PATH = os.path.join(CHECKPOINT_DIR, "hmu_gru_best.pth")

print("🧠 Using device:", device)
print("🔍 Scanning for preprocessed lip sequences...")

# =====================================================
# LOAD SAMPLE
# =====================================================
files = glob.glob(os.path.join(PROCESSED_DIR, "*.npy"))
if not files:
    raise FileNotFoundError(f"No .npy files found in {PROCESSED_DIR}")

sample_path = random.choice(files)
print(f"🎥 Randomly selected sample: {sample_path}")

# =====================================================
# LOAD MODEL + LABEL MAP
# =====================================================
meta, label_map = load_metadata()

# Handle both word→index and index→word formats safely
inv_label_map = {}
for k, v in label_map.items():
    if isinstance(v, int):
        # Normal format: "WORD" -> 0
        inv_label_map[v] = str(k).upper()
    else:
        # Reverse format: "0" -> "WORD"
        inv_label_map[int(k)] = str(v).upper()

num_classes = len(inv_label_map)
print(f"📊 Loaded metadata with {num_classes} classes.")
print(f"📦 Loading model from: {MODEL_PATH}")

model = HMUGRUModel(num_classes).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print("✅ Model loaded and ready for inference!\n")

# =====================================================
# LOAD SAMPLE & PREPARE
# =====================================================
x = np.load(sample_path)  # [T,1,64,64]
x = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(device)  # [1,T,1,64,64]

# =====================================================
# INFERENCE
# =====================================================
with torch.no_grad():
    out = model(x)
    pred_idx = torch.argmax(out, dim=1).item()

pred_word = inv_label_map.get(pred_idx, f"Unknown({pred_idx})")

# =====================================================
# RESULT
# =====================================================
print(f"🎯 Predicted word: {pred_word}")
print("✨ Inference complete — GPU accelerated.")
