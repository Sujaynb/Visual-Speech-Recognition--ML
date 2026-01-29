"""
record_lip_dataset.py
-----------------------------------------------------
Automatic lip dataset recorder with on-screen prompts.
Creates folders per word and records multiple short clips per word.
Author: Sujay N B
"""

import cv2
import os
import time
import random

# CONFIG
WORDS = [
    "HELLO", "YES", "NO", "PLEASE", "THANKS", "GOOD", "MORNING", "NIGHT", "SORRY", "HELP",
    "COME", "GO", "WAIT", "STOP", "START", "RIGHT", "LEFT", "UP", "DOWN", "HOME",
    "FRIEND", "WATER", "FOOD", "LOVE", "HATE", "HAPPY", "SAD", "OPEN", "CLOSE", "WORK"
]

SAVE_DIR = r"D:\Projects\LipReader\my_lip_dataset"
FPS = 25
DURATION = 2     # seconds per clip
TAKES_PER_WORD = 10  # number of clips to record for each word
CAM_INDEX = 0

os.makedirs(SAVE_DIR, exist_ok=True)

# Try to open camera
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("⚠️ Internal camera not found. Trying external...")
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise RuntimeError("❌ No camera accessible.")

# Record loop
print("🎬 Starting dataset recording...")
print("Press SPACE to start recording for each word, 'q' to quit.")

for word in WORDS:
    word_dir = os.path.join(SAVE_DIR, word)
    os.makedirs(word_dir, exist_ok=True)

    print(f"\n🗣 Recording word: {word}")
    for take in range(1, TAKES_PER_WORD + 1):
        print(f"   Ready for take {take} of {word}. Press SPACE to record...")
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Frame read error.")
                break
            display = frame.copy()
            cv2.putText(display, f"Word: {word}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,255), 3)
            cv2.putText(display, f"Take {take}/{TAKES_PER_WORD} - Press SPACE to Record", (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            cv2.imshow("Lip Recorder", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # start recording
                filename = os.path.join(word_dir, f"take{take}.avi")
                print(f"🎥 Recording: {filename}")
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                out = cv2.VideoWriter(filename, fourcc, FPS,
                                      (int(cap.get(3)), int(cap.get(4))))
                start = time.time()
                while time.time() - start < DURATION:
                    ret, frame = cap.read()
                    if not ret: break
                    out.write(frame)
                    cv2.imshow("Lip Recorder", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                out.release()
                print(f"✅ Saved: {filename}")
                break
            elif key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                exit("👋 Recording stopped manually.")

print("\n✅ All recordings completed successfully!")
cap.release()
cv2.destroyAllWindows()
