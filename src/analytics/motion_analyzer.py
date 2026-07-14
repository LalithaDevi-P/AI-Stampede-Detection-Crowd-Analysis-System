import cv2
import numpy as np
from src.analytics.zone_manager import ZoneManager

class MotionAnalyzer:
    def __init__(self):
        self.zone_manager = ZoneManager()
        # 🚀 FIX 1: Dropped from 2.5 to 0.5 to catch the extremely slow "crush shuffle"
        self.MIN_MAGNITUDE = 0.5 
        # 🚀 FIX 2: Dropped to 2% so even tiny localized movements trigger the math
        self.MIN_ACTIVE_PIXELS_RATIO = 0.02 

    def analyze_motion(self, prev_frame, curr_frame):
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )

        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
        zones = self.zone_manager.get_zones(curr_frame)
        zone_results = []

        for zone in zones:
            x1, y1 = zone["x1"], zone["y1"]
            x2, y2 = zone["x2"], zone["y2"]

            zone_mag = magnitude[y1:y2, x1:x2]
            zone_ang = angle[y1:y2, x1:x2]

            valid_motion_mask = zone_mag > self.MIN_MAGNITUDE
            active_pixels = np.sum(valid_motion_mask)
            total_pixels = zone_mag.size

            if active_pixels < (total_pixels * self.MIN_ACTIVE_PIXELS_RATIO):
                avg_speed = 0.0
                avg_direction = 0.0
            else:
                avg_speed = np.mean(zone_mag[valid_motion_mask])
                zone_ang_rad = np.deg2rad(zone_ang[valid_motion_mask])
                sin_mean = np.mean(np.sin(zone_ang_rad))
                cos_mean = np.mean(np.cos(zone_ang_rad))

                avg_direction = np.rad2deg(np.arctan2(sin_mean, cos_mean))
                if avg_direction < 0:
                    avg_direction += 360

            zone_results.append({
                "zone_id": zone["zone_id"],
                "avg_speed": round(float(avg_speed), 2),
                "avg_direction": round(float(avg_direction), 2)
            })

        return zone_results