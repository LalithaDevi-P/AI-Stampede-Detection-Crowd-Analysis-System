import os
import csv
import cv2
import numpy as np
import concurrent.futures 

from src.analytics.density_detector import DensityDetector
from src.analytics.surge_detector import SurgeDetector
from src.analytics.opposing_flow_detector import OpposingFlowDetector
from src.analytics.turbulence_detector import TurbulenceDetector
from src.analytics.bottleneck_detector import BottleneckDetector
from src.fall_detection.fall_detector import FallDetector 

DATASET_DIR = "dataset_raw"
OUTPUT_CSV = "features/training_dataset_fused.csv"
FRAME_INTERVAL = 10 
# 🚀 FIX: Increased to 3 seconds (90 frames) to properly track crowd momentum
FPS_WINDOW = 90 

CATEGORY_MAPPING = {
    "safe": "SAFE",
    "dense_crowd": "DENSE",
    "medium_risk": "MEDIUM",
    "high_risk": "HIGH"
}
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")

def process_single_video(args):
    video_path, label = args
    try:
        density_detector = DensityDetector()
        surge_detector = SurgeDetector()
        opposing_detector = OpposingFlowDetector()
        turbulence_detector = TurbulenceDetector()
        bottleneck_detector = BottleneckDetector()
        fall_detector = FallDetector() 

        cap = cv2.VideoCapture(video_path)
        video_rows = []
        sampled_frames = []
        
        frame_count = 0
        second_tracker = 1

        while True:
            ret, frame = cap.read()
            if not ret: break
            
            if frame_count % FRAME_INTERVAL == 0:
                frame = cv2.resize(frame, (640, 360))
                sampled_frames.append(frame.copy())
            
            frame_count += 1
            
            if frame_count % FPS_WINDOW == 0:
                if len(sampled_frames) >= 2:
                    occupancies = []
                    high_density_count = 0

                    for f in sampled_frames:
                        for zone in density_detector.detect_density(f):
                            occupancies.append(zone.get("occupancy", 0))
                            if zone.get("density_level") == "HIGH":
                                high_density_count += 1

                    max_hazard = 0.0
                    for f in sampled_frames:
                        # Assuming fall_detector returns (hazard_score, fallen_boxes)
                        res = fall_detector.detect_falls(f)
                        if isinstance(res, tuple):
                            hazard_score = res[0]
                        else:
                            hazard_score = res
                        if hazard_score > max_hazard:
                            max_hazard = hazard_score

                    mild_surge = moderate_surge = severe_surge = 0
                    opposing_events = moderate_turbulence = high_turbulence = 0
                    high_bottleneck = moderate_bottleneck = 0
                    variances = []

                    for i in range(1, len(sampled_frames)):
                        prev = sampled_frames[i - 1]
                        curr = sampled_frames[i]

                        _, surge_results = surge_detector.detect_surge(prev, curr)
                        for z in surge_results:
                            lvl = z.get("surge_level")
                            if lvl == "MILD": mild_surge += 1
                            elif lvl == "MODERATE": moderate_surge += 1
                            elif lvl == "SEVERE": severe_surge += 1

                        opposing_events += len(opposing_detector.detect_opposing_flow(prev, curr))

                        for z in turbulence_detector.detect_turbulence(prev, curr):
                            variances.append(z.get("variance", 0))
                            lvl = z.get("turbulence_level")
                            if lvl == "HIGH": high_turbulence += 1
                            elif lvl == "MODERATE": moderate_turbulence += 1
                            
                        for b in bottleneck_detector.detect_bottlenecks(prev, curr):
                            if b.get("level") == "HIGH": high_bottleneck += 1
                            elif b.get("level") == "MODERATE": moderate_bottleneck += 1

                    frames_len = len(sampled_frames)
                    pairs_len = max(1, frames_len - 1)
                    
                    # 🚀 FIX: Collecting all 13 Deep Physical Features directly
                    raw_metrics = {
                        "AvgOccupancy": float(np.mean(occupancies)) if occupancies else 0.0,
                        "MaxOccupancy": float(np.max(occupancies)) if occupancies else 0.0,
                        "HighDensityRatio": high_density_count / (frames_len * 8), 
                        "MildSurgeRate": mild_surge / pairs_len,
                        "ModerateSurgeRate": moderate_surge / pairs_len,
                        "SevereSurgeRate": severe_surge / pairs_len,
                        "OpposingRate": opposing_events / pairs_len,
                        "AvgVariance": float(np.mean(variances)) if variances else 0.0,
                        "ModerateTurbulenceRate": moderate_turbulence / pairs_len,
                        "HighTurbulenceRate": high_turbulence / pairs_len,
                        "HighBottleneckRate": high_bottleneck / pairs_len, 
                        "ModerateBottleneckRate": moderate_bottleneck / pairs_len, 
                        "FallEventRate": max_hazard  
                    }

                    row_id = f"{os.path.basename(video_path)}_sec{second_tracker}"
                    video_rows.append({"Video": row_id, **raw_metrics, "Label": label})
                
                sampled_frames = []
                second_tracker += 1

        cap.release()
        print(f"[✔] Finished: {os.path.basename(video_path)}", flush=True)
        return video_rows

    except Exception as e:
        print(f"[X] Error on {os.path.basename(video_path)}: {e}")
        return []

def main():
    os.makedirs("features", exist_ok=True)
    video_tasks = []

    for folder, label in CATEGORY_MAPPING.items():
        folder_path = os.path.join(DATASET_DIR, folder)
        if not os.path.exists(folder_path): continue
        videos = [f for f in os.listdir(folder_path) if f.lower().endswith(VIDEO_EXTENSIONS)]
        for video in videos:
            video_tasks.append((os.path.join(folder_path, video), label))

    print(f"\n[*] Starting Extraction for {len(video_tasks)} videos...")
    dataset_rows = []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as executor:
        results = executor.map(process_single_video, video_tasks)
        for windowed_rows in results:
            if windowed_rows:
                dataset_rows.extend(windowed_rows)

    fieldnames = [
        "Video", "AvgOccupancy", "MaxOccupancy", "HighDensityRatio", 
        "MildSurgeRate", "ModerateSurgeRate", "SevereSurgeRate", "OpposingRate", 
        "AvgVariance", "ModerateTurbulenceRate", "HighTurbulenceRate", 
        "HighBottleneckRate", "ModerateBottleneckRate", "FallEventRate", "Label"
    ]

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(dataset_rows)

    print(f"\n[*] SUPER-EXTRACTION COMPLETE! {len(dataset_rows)} rows saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()