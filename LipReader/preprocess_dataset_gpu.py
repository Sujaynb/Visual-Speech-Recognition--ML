"""
GPU-Accelerated Video Preprocessing Script
------------------------------------------
Processes .avi lip-reading videos using PyTorch + CUDA.
Per-video .npy files are saved as [T, 1, 64, 64].
"""

import os
import cv2
import json
import torch
import numpy as np
from tqdm import tqdm
from glob import glob
from sklearn.model_selection import train_test_split

# ========================================
# CONFIG
# ========================================
VIDEO_ROOT = r"D:\Projects\LipReader\dataset_final"
OUTPUT_DIR = r"D:\Projects\LipReader\processed_dataset_gpu"

FPS = 25
FRAME_SIZE = (64, 64)
SEQUENCE_LEN = 75
TEST_SPLIT = 0.1
VAL_SPLIT = 0.1
RANDOM_SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========================================
# GPU HELPERS
# ========================================
@torch.no_grad()
def gpu_preprocess_frame(frame_bgr):
    """Convert BGR→Gray→Resize→Normalize on GPU using PyTorch."""
    # Convert BGR to RGB
    frame_rgb = torch.from_numpy(frame_bgr[:, :, ::-1].copy()).to(DEVICE).float()
    # Normalize to 0-1
    frame_rgb = frame_rgb / 255.0
    # Convert to grayscale using weights
    gray = 0.2989 * frame_rgb[:, :, 0] + 0.5870 * frame_rgb[:, :, 1] + 0.1140 * frame_rgb[:, :, 2]
    gray = gray.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    # Resize using bilinear interpolation
    resized = torch.nn.functional.interpolate(gray, size=FRAME_SIZE, mode="bilinear", align_corners=False)
    return resized.squeeze(0).squeeze(0)  # [64,64]


def extract_frames_gpu(video_path, target_fps=FPS):
    """Extract frames and send preprocessing to GPU."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    interval = int(max(1, round(orig_fps / target_fps)))
    frames = []
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % interval == 0:
            processed = gpu_preprocess_frame(frame)
            frames.append(processed)
        idx += 1

    cap.release()
    return frames


def pad_or_truncate(frames, target_len=SEQUENCE_LEN):
    """Pad/truncate to fixed sequence length on GPU."""
    num_frames = len(frames)
    if num_frames == 0:
        raise ValueError("Empty frame list.")

    if num_frames < target_len:
        pad_frame = torch.zeros_like(frames[0])
        for _ in range(target_len - num_frames):
            frames.append(pad_frame)
    elif num_frames > target_len:
        frames = frames[:target_len]

    video_tensor = torch.stack(frames, dim=0)  # [T,H,W]
    return video_tensor.unsqueeze(1)           # [T,1,64,64]


def parse_label_from_filename(path):
    """Extract numeric label from filename: word_label_speaker.avi"""
    fname = os.path.basename(path)
    parts = fname.split('_')
    if len(parts) < 3:
        raise ValueError(f"Invalid filename: {fname}")
    return int(parts[1])

# ========================================
# MAIN
# ========================================
def main():
    print(f"🔍 Using device: {DEVICE}")
    print(f"Scanning {VIDEO_ROOT} for videos...\n")
    video_files = glob(os.path.join(VIDEO_ROOT, "**", "*.avi"), recursive=True)
    print(f"Found {len(video_files)} video files.\n")

    metadata = {"device": str(DEVICE), "fps": FPS, "frame_size": FRAME_SIZE,
                "sequence_length": SEQUENCE_LEN, "videos": []}

    X_paths, y_labels = [], []

    for vid_path in tqdm(video_files, desc="Processing videos on GPU"):
        try:
            frames = extract_frames_gpu(vid_path)
            tensor = pad_or_truncate(frames)           # [T,1,64,64]
            arr = tensor.cpu().numpy().astype(np.float32)

            label = parse_label_from_filename(vid_path)
            base = os.path.splitext(os.path.basename(vid_path))[0]
            save_path = os.path.join(OUTPUT_DIR, f"{base}.npy")
            np.save(save_path, arr)

            X_paths.append(save_path)
            y_labels.append(label)
            metadata["videos"].append({"file": save_path, "label": label})

        except Exception as e:
            print(f"❌ Error processing {vid_path}: {e}")

    # ==============================
    # SPLITS
    # ==============================
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_paths, y_labels, test_size=(VAL_SPLIT + TEST_SPLIT),
        random_state=RANDOM_SEED, stratify=y_labels
    )

    val_ratio = VAL_SPLIT / (VAL_SPLIT + TEST_SPLIT)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - val_ratio),
        random_state=RANDOM_SEED, stratify=y_temp
    )

    # Write split files
    def write_list(name, data):
        with open(os.path.join(OUTPUT_DIR, f"{name}.txt"), "w") as f:
            f.write("\n".join(data))

    write_list("train", X_train)
    write_list("val", X_val)
    write_list("test", X_test)

    metadata.update({
        "num_train": len(X_train),
        "num_val": len(X_val),
        "num_test": len(X_test)
    })

    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4)

    print("\n✅ GPU preprocessing complete!")
    print(f"Saved outputs in: {OUTPUT_DIR}")
    print(f"Train/Val/Test: {len(X_train)}/{len(X_val)}/{len(X_test)}")

# ========================================
# ENTRY
# ========================================
if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    main()
