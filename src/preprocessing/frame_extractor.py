import cv2
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(BASE_DIR, "dataset_raw")
OUTPUT_PATH = os.path.join(BASE_DIR, "frames")

categories = ["safe", "medium_risk", "high_risk", "dense_crowd"]

for category in categories:
    input_folder = os.path.join(DATASET_PATH, category)
    output_folder = os.path.join(OUTPUT_PATH, category)
    os.makedirs(output_folder, exist_ok=True)

    for video in os.listdir(input_folder):
        video_path = os.path.join(input_folder, video)
        cap = cv2.VideoCapture(video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        frame_count = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret: break

            if frame_count % fps == 0:
                # 🚀 FIX: Maintained 16:9 aspect ratio so YOLO geometry works
                frame = cv2.resize(frame, (640, 360))
                filename = f"{video[:-4]}_frame_{saved_count}.jpg"
                cv2.imwrite(os.path.join(output_folder, filename), frame)
                saved_count += 1
            frame_count += 1
        cap.release()