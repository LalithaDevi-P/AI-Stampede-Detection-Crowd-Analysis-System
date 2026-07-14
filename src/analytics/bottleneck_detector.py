import cv2
import os
from src.analytics.motion_analyzer import MotionAnalyzer
from src.analytics.turbulence_detector import TurbulenceDetector

class BottleneckDetector:
    def __init__(self):
        self.motion_analyzer = MotionAnalyzer()
        self.turbulence_detector = TurbulenceDetector()
        self.neighbors = {
            1: [2, 5], 2: [1, 3, 6], 3: [2, 4, 7], 4: [3, 8],
            5: [1, 6], 6: [2, 5, 7], 7: [3, 6, 8], 8: [4, 7]
        }

    def detect_bottlenecks(self, prev_frame, curr_frame):
        motion_results = self.motion_analyzer.analyze_motion(prev_frame, curr_frame)
        turbulence_results = self.turbulence_detector.detect_turbulence(prev_frame, curr_frame)

        speed_map = {zone["zone_id"]: zone["avg_speed"] for zone in motion_results}
        turbulence_map = {zone["zone_id"]: zone["turbulence_level"] for zone in turbulence_results}
        bottlenecks = []

        for zone_id, neighbors in self.neighbors.items():
            zone_speed = speed_map.get(zone_id, 0.0)
            neighbor_speeds = [speed_map.get(n, 0.0) for n in neighbors]

            avg_neighbor_speed = sum(neighbor_speeds) / len(neighbor_speeds) if neighbor_speeds else 0.0

            # ARCHITECTURAL FIX: Zero-division fallback for stationary crowds
            if avg_neighbor_speed == 0:
                speed_ratio = 0.0
            else:
                speed_ratio = zone_speed / avg_neighbor_speed

            turbulence = turbulence_map.get(zone_id, "LOW")
            level = "NONE"

            if speed_ratio >= 1.40 and turbulence in ["MODERATE", "HIGH"]:
                level = "HIGH"
            elif speed_ratio >= 1.30 and turbulence == "HIGH":
                level = "MODERATE"

            if level != "NONE":
                bottlenecks.append({
                    "zone_id": zone_id,
                    "speed_ratio": round(speed_ratio, 2),
                    "turbulence": turbulence,
                    "level": level
                })
        return bottlenecks