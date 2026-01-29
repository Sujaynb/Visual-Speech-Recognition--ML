import cv2
import torch
import numpy as np
import mediapipe as mp
import time
from train_hmu_gru_v2 import HMUGRUModel, load_metadata, device, CHECKPOINT_DIR

# ============================================================
# CONFIGURATION
# ============================================================
SEQ_LEN = 60
FRAME_SIZE = 64
MODEL_PATH = f"{CHECKPOINT_DIR}/hmu_gru_best.pth"
DISPLAY_HOLD_TIME = 2.5  # seconds to keep predictions visible
MOUTH_MOVEMENT_THRESHOLD = 1.5  # adjust if sensitivity is off

# ============================================================
# LOAD MODEL + LABEL MAP
# ============================================================
meta, label_map = load_metadata()
inv_label_map = {}
for k, v in label_map.items():
    if isinstance(v, int):
        inv_label_map[v] = str(k).upper()
    else:
        inv_label_map[int(k)] = str(v).upper()

num_classes = len(inv_label_map)
print(f"🧠 Using device: {device}")
print(f"📊 Loaded {num_classes} classes.")

model = HMUGRUModel(num_classes).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# ============================================================
# MEDIAPIPE FACE MESH
# ============================================================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def extract_lip_roi(frame):
    """Extract cropped lips region and return ROI + mouth openness."""
    h, w, _ = frame.shape
    results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not results.multi_face_landmarks:
        return None, 0
    landmarks = results.multi_face_landmarks[0].landmark
    lip_points = [61, 291, 0, 17, 78, 308, 13, 14, 82, 312, 87, 317]
    xs = [int(landmarks[i].x * w) for i in lip_points]
    ys = [int(landmarks[i].y * h) for i in lip_points]
    x1, y1, x2, y2 = max(min(xs) - 10, 0), max(min(ys) - 10, 0), min(max(xs) + 10, w), min(max(ys) + 10, h)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return None, 0
    roi = cv2.resize(roi, (FRAME_SIZE, FRAME_SIZE))
    roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Simple mouth movement metric (vertical distance between lips)
    top_lip_y = (landmarks[13].y + landmarks[14].y) / 2
    bottom_lip_y = (landmarks[17].y + landmarks[0].y) / 2
    movement = abs(top_lip_y - bottom_lip_y) * h * 100  # scaled distance
    return roi / 255.0, movement

# ============================================================
# LIVE DEMO LOOP
# ============================================================
cap = cv2.VideoCapture(0)
frames = []
movement_history = []
prev_pred = ""
top3_preds = []
last_pred_time = 0
print("\n🎥 Starting live lip-reading... (press Q to quit)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    roi, mouth_movement = extract_lip_roi(frame)
    if roi is not None:
        frames.append(roi)
        movement_history.append(mouth_movement)
        if len(frames) > SEQ_LEN:
            frames.pop(0)
            movement_history.pop(0)

        avg_movement = np.mean(movement_history[-10:]) if movement_history else 0

        # Detect if mouth is mostly still
        if avg_movement < MOUTH_MOVEMENT_THRESHOLD:
            status_text = "😐 No mouth movement detected"
            cv2.putText(frame, status_text, (30, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        else:
            status_text = ""

        # Run prediction only when enough frames & not too frequent
        if len(frames) == SEQ_LEN and avg_movement > MOUTH_MOVEMENT_THRESHOLD and (time.time() - last_pred_time > DISPLAY_HOLD_TIME):
            x = np.stack(frames, axis=0)[None, :, None, :, :]
            x = torch.tensor(x, dtype=torch.float32).to(device)

            with torch.no_grad():
                out = model(x)
                probs = torch.softmax(out, dim=1)
                top3 = torch.topk(probs, k=3)
                top3_indices = top3.indices[0].tolist()
                top3_values = top3.values[0].tolist()

            top3_preds = [(inv_label_map.get(i, f"Unknown({i})"), float(v)) for i, v in zip(top3_indices, top3_values)]
            prev_pred = top3_preds[0][0]
            last_pred_time = time.time()

    # ========================================================
    # DISPLAY SECTION
    # ========================================================
    y0 = 50
    cv2.putText(frame, f"Top Predictions:", (30, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    for i, (word, conf) in enumerate(top3_preds[:3]):
        text = f"{i+1}. {word} ({conf:.2f})"
        cv2.putText(frame, text, (30, y0 + (i+1)*35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    if roi is not None and avg_movement < MOUTH_MOVEMENT_THRESHOLD:
        cv2.putText(frame, "😐 No mouth movement detected", (30, y0 + 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("🎯 Live LipReader (Press Q to Quit)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\n✅ Live demo ended.")
