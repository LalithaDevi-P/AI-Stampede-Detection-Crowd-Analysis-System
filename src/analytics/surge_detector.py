import cv2
import os

from src.analytics.motion_analyzer import MotionAnalyzer


class SurgeDetector:

    def __init__(self):
        self.motion_analyzer = MotionAnalyzer()

    def detect_surge(self, prev_frame, curr_frame):

        results = self.motion_analyzer.analyze_motion(
            prev_frame,
            curr_frame
        )

        # Calculate average speed safely
        if len(results) > 0:
            overall_avg_speed = sum(zone["avg_speed"] for zone in results) / len(results)
        else:
            overall_avg_speed = 0.0

        surge_results = []

        for zone in results:

            # ARCHITECTURAL FIX: Stop the Division by Zero!
            if overall_avg_speed == 0:
                ratio = 0.0
            else:
                ratio = zone["avg_speed"] / overall_avg_speed

            if ratio >= 1.50:
                level = "SEVERE"
            elif ratio >= 1.35:
                level = "MODERATE"
            elif ratio >= 1.20:
                level = "MILD"
            else:
                level = "NONE"

            surge_results.append({
                "zone_id": zone["zone_id"],
                "speed": zone["avg_speed"],
                "ratio": round(ratio, 2),
                "surge_level": level
            })

        return overall_avg_speed, surge_results


if __name__ == "__main__":

    path = os.path.join("motion_frames", "high_risk")

    images = sorted(os.listdir(path))

    prev_frame = cv2.imread(
        os.path.join(path, images[0])
    )

    curr_frame = cv2.imread(
        os.path.join(path, images[1])
    )

    detector = SurgeDetector()

    avg_speed, surge_results = detector.detect_surge(
        prev_frame,
        curr_frame
    )

    print(f"\nOverall Average Speed: {avg_speed:.2f}\n")

    for zone in surge_results:

        if zone["surge_level"] != "NONE":

            print(
                f"Zone {zone['zone_id']}: "
                f"{zone['surge_level']} SURGE "
                f"(Speed={zone['speed']}, "
                f"Ratio={zone['ratio']})"
            )