import cv2
import numpy as np
from src.analytics.zone_manager import ZoneManager

class DensityDetector:
    def __init__(self):
        self.zone_manager = ZoneManager()

    def detect_density(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 🚀 RESTORED TO ORIGINAL TRAINING STATE
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(gray, 30, 100)

        zones = self.zone_manager.get_zones(frame)
        density_results = []

        for zone in zones:
            x1, y1 = zone["x1"], zone["y1"]
            x2, y2 = zone["x2"], zone["y2"]

            zone_edges = edges[y1:y2, x1:x2]
            edge_pixels = np.count_nonzero(zone_edges)
            total_pixels = zone_edges.size
            occupancy = (edge_pixels / total_pixels) * 100

            if occupancy >= 25:
                level = "HIGH"
            elif occupancy >= 12:
                level = "MODERATE"
            else:
                level = "LOW"

            density_results.append({
                "zone_id": zone["zone_id"],
                "occupancy": round(occupancy, 1),
                "density_level": level
            })

        return density_results