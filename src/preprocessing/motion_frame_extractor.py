import cv2
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATASET_PATH = os.path.join(BASE_DIR, "dataset_raw")
OUTPUT_PATH = os.path.join(BASE_DIR, "motion_frames")

categories = ["safe", "medium_risk", "high_risk", "dense_crowd"]
FRAME_INTERVAL = 5   

for category in categories:
    input_folder = os.path.join(DATASET_PATH, category)
    output_folder = os.path.join(OUTPUT_PATH, category)
    os.makedirs(output_folder, exist_ok=True)

    for video in os.listdir(input_folder):
        video_path = os.path.join(input_folder, video)
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret: break

            if frame_count % FRAME_INTERVAL == 0:
                # 🚀 FIX: Maintained 16:9 aspect ratio
                frame = cv2.resize(frame, (640, 360))
                filename = f"{video[:-4]}_motion_{saved_count}.jpg"
                cv2.imwrite(os.path.join(output_folder, filename), frame)
                saved_count += 1
            frame_count += 1
        cap.release()