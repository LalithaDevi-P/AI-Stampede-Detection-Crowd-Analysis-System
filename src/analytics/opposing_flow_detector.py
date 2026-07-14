import cv2
import os
from src.analytics.motion_analyzer import MotionAnalyzer

class OpposingFlowDetector:
    def __init__(self, threshold=120):
        self.motion_analyzer = MotionAnalyzer()
        self.threshold = threshold
        self.neighbors = {
            1: [2, 5], 2: [1, 3, 6], 3: [2, 4, 7], 4: [3, 8],
            5: [1, 6], 6: [2, 5, 7], 7: [3, 6, 8], 8: [4, 7]
        }

    def angle_difference(self, angle1, angle2):
        diff = abs(angle1 - angle2)
        if diff > 180:
            diff = 360 - diff
        return diff

    def detect_opposing_flow(self, prev_frame, curr_frame):
        results = self.motion_analyzer.analyze_motion(prev_frame, curr_frame)

        # ARCHITECTURAL FIX: Ignore directions for non-moving (clapping) zones
        direction_map = {
            zone["zone_id"]: zone["avg_direction"]
            for zone in results if zone["avg_speed"] > 0
        }

        opposing_pairs = []
        checked = set()

        for zone_id, neighbors in self.neighbors.items():
            if zone_id not in direction_map:
                continue
            for neighbor in neighbors:
                if neighbor not in direction_map:
                    continue

                pair = tuple(sorted((zone_id, neighbor)))
                if pair in checked:
                    continue
                checked.add(pair)

                diff = self.angle_difference(direction_map[zone_id], direction_map[neighbor])
                if diff >= self.threshold:
                    opposing_pairs.append({
                        "zone_1": zone_id,
                        "zone_2": neighbor,
                        "angle_difference": round(diff, 2)
                    })
        return opposing_pairs