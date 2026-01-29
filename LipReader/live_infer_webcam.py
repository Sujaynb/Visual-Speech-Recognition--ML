"""
live_infer_webcam.py
----------------------------------------------------------
Real-time lip reading using trained HMU-GRU model.
Detects lips via Mediapipe and predicts spoken word.
"""

import cv2, torch, numpy as np, mediapipe as mp, time, os
from train_hmu_gru_v2 import HMUGRUModel, load_metadata, device, CHECKPOINT_DIR

# =====================================================
# LOAD MODEL + LABELS
# =====================================================
meta, label_map = load_metadata()
inv_label_map = {v: k for k, v in label_map.items()}  # reverse mapping
num_classes = len(label_map)

model = HMUGRUModel(num_classes).to(device)
model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, "hmu_gru_best.pth"), map_location=device))
model.eval()
print("✅ Model loaded for live inference!")

# =====================================================
# MEDIAPIPE SETUP
# =====================================================
mp_face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)

def extract_lip_region(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = mp_face_mesh.process(rgb)
    if not result.multi_face_landmarks:
        return None
    h, w, _ = frame.shape
    lm = result.multi_face_landmarks[0].landmark
    xs = [lm[i].x * w for i in range(48, 68)]
    ys = [lm[i].y * h for i in range(48, 68)]
    x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    size = int(max(x2 - x1, y2 - y1) * 2)
    x1, y1 = max(0, cx - size // 2), max(0, cy - size // 2)
    x2, y2 = min(w, cx + size // 2), min(h, cy + size // 2)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(cv2.resize(crop, (64, 64)), cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32) / 255.0
    return gray

# =====================================================
# LIVE CAPTURE LOOP
# =====================================================
SEQ_LEN = 60
cap = cv2.VideoCapture(0)
print("\n🎥 Camera started! Speak a word silently... (Press Q to quit)\n")

frames, last_pred, t0 = [], None, time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    lip = extract_lip_region(frame)
    if lip is not None:
        frames.append(lip)
        if len(frames) > SEQ_LEN:
            frames.pop(0)

        if len(frames) == SEQ_LEN:
            x = np.stack(frames)[:, None, :, :]
            x = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(x)
                pred = torch.argmax(out, dim=1).item()
                word = inv_label_map[pred]
                last_pred = word
            frames.clear()  # reset buffer

    # Show webcam with prediction
    display = frame.copy()
    if last_pred:
        cv2.putText(display, f"Prediction: {last_pred}", (40, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)
    cv2.imshow("Lip Reader (Press Q to quit)", display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\n🛑 Camera closed.")
