import os
import cv2
from collections import defaultdict

SPEAKER3_ROOT = r"D:\Projects\LipReader\dataset_final\speaker3"
OUTPUT_ROOT = r"D:\Projects\LipReader\my_lip_dataset"
FPS = 25

def group_frames_by_take(word_path):
    groups = defaultdict(list)

    for f in os.listdir(word_path):
        if f.lower().endswith(".png"):
            take_id = f.split("_")[0]   # "0000", "0001", etc.
            groups[take_id].append(f)

    return groups


def frames_to_video(frames_folder, frame_list, output_video):
    frame_list = sorted(frame_list)

    first = cv2.imread(os.path.join(frames_folder, frame_list[0]))
    if first is None:
        print("[ERROR] Cannot read:", frame_list[0])
        return False

    h, w, _ = first.shape
    writer = cv2.VideoWriter(output_video,
                             cv2.VideoWriter_fourcc(*'XVID'),
                             FPS, (w, h))

    for f in frame_list:
        img = cv2.imread(os.path.join(frames_folder, f))
        if img is not None:
            writer.write(img)

    writer.release()
    return True


def convert_dataset():
    for word in os.listdir(SPEAKER3_ROOT):
        word_path = os.path.join(SPEAKER3_ROOT, word)
        if not os.path.isdir(word_path):
            continue

        print(f"\n🔤 Processing word: {word}")

        # where to save output videos
        out_word_dir = os.path.join(OUTPUT_ROOT, word)
        os.makedirs(out_word_dir, exist_ok=True)

        # group frames by take prefix
        groups = group_frames_by_take(word_path)

        if not groups:
            print("   ❌ No PNG frames found.")
            continue

        for take_id, frame_list in groups.items():
            output_video = os.path.join(out_word_dir, f"{word}_speaker3_take{take_id}.avi")

            print(f"   🎥 Creating video for take {take_id} with {len(frame_list)} frames")
            ok = frames_to_video(word_path, frame_list, output_video)

            if ok:
                print(f"      ✅ Saved: {output_video}")
            else:
                print(f"      ❌ Failed to save: {output_video}")


if __name__ == "__main__":
    convert_dataset()
    print("\n🎉 DONE — All PNG frames grouped, converted and merged!")
