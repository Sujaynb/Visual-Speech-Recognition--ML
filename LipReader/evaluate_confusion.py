"""
evaluate_confusion.py
----------------------------------------------------------
Visualizes confusion matrix for lip-reading model.
"""

import os, torch, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader
from train_hmu_gru_v2 import HMUGRUModel, LipDataset, load_metadata, device, DATA_DIR, CHECKPOINT_DIR

# =====================================================
# LOAD MODEL + DATA
# =====================================================
meta, label_map = load_metadata()
num_classes = len(label_map)
model = HMUGRUModel(num_classes).to(device)
model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, "hmu_gru_best.pth"), map_location=device))
model.eval()

dataset = LipDataset(DATA_DIR, label_map)
total = len(dataset)
test_len = int(0.1 * total)
val_len = int(0.1 * total)
train_len = total - val_len - test_len
_, _, test_set = torch.utils.data.random_split(dataset, [train_len, val_len, test_len])
loader = DataLoader(test_set, batch_size=8, shuffle=False)

# =====================================================
# COLLECT PREDICTIONS
# =====================================================
y_true, y_pred = [], []

with torch.no_grad():
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        preds = torch.argmax(out, dim=1)
        y_true.extend(y.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

# =====================================================
# CONFUSION MATRIX
# =====================================================
cm = confusion_matrix(y_true, y_pred)
labels = [label_map[i] for i in range(num_classes)]

plt.figure(figsize=(12, 10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
disp.plot(xticks_rotation=90, cmap="Blues", values_format='d')
plt.title("Lip Reading Confusion Matrix (30 Classes)")
plt.tight_layout()
plt.show()
