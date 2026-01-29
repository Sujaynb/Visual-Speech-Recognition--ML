"""
preprocess_lip_gpu.py
----------------------------------------------------------
Final GPU + Mediapipe lip-region extraction pipeline
for Sujay's LipReader project.
"""

import os, cv2, json, numpy as np, torch
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import mediapipe as mp

# =====================================================
# CONFIG
# =====================================================
VIDEO_ROOT = r"D:\Projects\LipReader\my_lip_dataset"
OUTPUT_DIR = r"D:\Projects\LipReader\processed_lips_gpu"
SEQ_LEN     = 60
FRAME_SIZE  = 64
FPS_TARGET  = 25

os.makedirs(OUTPUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔍 Using device: {device}", flush=True)

# =====================================================
# MEDIAPIPE SETUP
# =====================================================
mp_face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)

def extract_lip_region(frame):
    """Extract cropped lip region (64×64 grayscale)."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_face_mesh.process(rgb)
    if not results.multi_face_landmarks:
        return None
    h, w, _ = frame.shape
    lm = results.multi_face_landmarks[0].landmark
    xs = [lm[i].x * w for i in range(48, 68)]
    ys = [lm[i].y * h for i in range(48, 68)]
    x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
    cx, cy = (x1+x2)//2, (y1+y2)//2
    size = int(max(x2-x1, y2-y1) * 2)
    x1, y1 = max(0, cx-size//2), max(0, cy-size//2)
    x2, y2 = min(w, cx+size//2), min(h, cy+size//2)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(cv2.resize(crop, (FRAME_SIZE, FRAME_SIZE)), cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # optional contrast enhancement
    return gray

# =====================================================
# VIDEO -> NUMPY
# =====================================================
def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    if not cap.isOpened():
        return None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        lip = extract_lip_region(frame)
        if lip is not None:
            frames.append(lip)
    cap.release()
    if len(frames) == 0:
        return None

    step = max(1, int(len(frames)/SEQ_LEN))
    frames = frames[::step][:SEQ_LEN]
    if len(frames) < SEQ_LEN:
        pad = SEQ_LEN - len(frames)
        frames += [np.zeros((FRAME_SIZE, FRAME_SIZE), np.uint8)] * pad

    arr = np.stack(frames).astype(np.float32) / 255.0
    arr = arr[:, None, :, :]
    return arr

# =====================================================
# MAIN
# =====================================================
def main():
    print(f"📂 Scanning {VIDEO_ROOT}...", flush=True)
    video_files, labels, label_map, idx = [], [], {}, 0

    for word in sorted(os.listdir(VIDEO_ROOT)):
        wdir = os.path.join(VIDEO_ROOT, word)
        if not os.path.isdir(wdir): continue
        if word not in label_map:
            label_map[word] = idx; idx += 1
        for f in os.listdir(wdir):
            if f.lower().endswith(".avi"):
                video_files.append(os.path.join(wdir, f))
                labels.append(label_map[word])

    print(f"Found {len(video_files)} videos across {len(label_map)} words.", flush=True)

    X_train, X_temp, y_train, y_temp = train_test_split(video_files, labels, test_size=0.2, stratify=labels, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
    splits = {"train": X_train, "val": X_val, "test": X_test}
    counts = {k: len(v) for k,v in splits.items()}

    for split, vids in splits.items():
        print(f"\n🧩 Processing {split} set ({len(vids)} videos)...", flush=True)
        for path in tqdm(vids):
            arr = process_video(path)
            if arr is None:
                continue
            lbl = label_map[os.path.basename(os.path.dirname(path))]
            name = os.path.splitext(os.path.basename(path))[0]
            np.save(os.path.join(OUTPUT_DIR, f"{name}_{lbl}.npy"), arr)

    meta = {"seq_len": SEQ_LEN, "frame_size": FRAME_SIZE, "fps": FPS_TARGET,
            "label_map": label_map, "counts": counts}
    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=4)

    print("\n✅ Lip-region preprocessing done!", flush=True)
    print(f"Saved in {OUTPUT_DIR}")
    print(f"Train/Val/Test = {counts['train']}/{counts['val']}/{counts['test']}")

if __name__ == "__main__":
    main()
