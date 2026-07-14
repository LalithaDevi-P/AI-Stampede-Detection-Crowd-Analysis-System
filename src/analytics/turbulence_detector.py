import cv2
import os
import numpy as np

from src.analytics.motion_analyzer import MotionAnalyzer


class TurbulenceDetector:

    def __init__(self):
        self.motion_analyzer = MotionAnalyzer()

    def circular_std(self, angles):
        """Calculate circular standard deviation with error handling"""
        try:
            angles_rad = np.deg2rad(angles)

            sin_mean = np.mean(np.sin(angles_rad))
            cos_mean = np.mean(np.cos(angles_rad))

            R = np.sqrt(sin_mean**2 + cos_mean**2)
            
            # Clamp R to valid range [0, 1] to avoid log errors
            R = np.clip(R, 0, 0.9999)

            if R <= 0:
                return 0.0

            circular_std = np.sqrt(max(0, -2 * np.log(R)))
            result = np.rad2deg(circular_std)
            
            # Handle NaN values
            if np.isnan(result) or np.isinf(result):
                return 0.0
            
            return float(result)
        except Exception:
            return 0.0

    def detect_turbulence(self, prev_frame, curr_frame):

        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )

        magnitude, angle = cv2.cartToPolar(
            flow[..., 0], flow[..., 1], angleInDegrees=True
        )

        zones = self.motion_analyzer.zone_manager.get_zones(curr_frame)
        turbulence_results = []

        for zone in zones:
            x1, y1 = zone["x1"], zone["y1"]
            x2, y2 = zone["x2"], zone["y2"]

            zone_mag = magnitude[y1:y2, x1:x2]
            zone_ang = angle[y1:y2, x1:x2]

            # ARCHITECTURAL FIX: Filter out clapping/micro-motions (Must be > 2.5 magnitude)
            mask = zone_mag > 2.5

            if np.sum(mask) < (zone_mag.size * 0.05): # Less than 5% of zone moving
                variance = 0.0
            else:
                variance = self.circular_std(zone_ang[mask])

            if variance >= 80:
                level = "HIGH"
            elif variance >= 40:
                level = "MODERATE"
            else:
                level = "LOW"

            turbulence_results.append({
                "zone_id": zone["zone_id"],
                "variance": round(float(variance), 2),
                "turbulence_level": level
            })

        return turbulence_results


if __name__ == "__main__":

    path = os.path.join("motion_frames", "dense_crowd")

    images = sorted(os.listdir(path))

    prev_frame = cv2.imread(
        os.path.join(path, images[0])
    )

    curr_frame = cv2.imread(
        os.path.join(path, images[1])
    )

    detector = TurbulenceDetector()

    results = detector.detect_turbulence(
        prev_frame,
        curr_frame
    )

    print("\nTurbulence Results:\n")

    for zone in results:

        print(
            f"Zone {zone['zone_id']}: "
            f"{zone['turbulence_level']} "
            f"(Variance={zone['variance']}°)"
        )