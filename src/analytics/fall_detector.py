import cv2
import numpy as np
from src.analytics.motion_analyzer import MotionAnalyzer
from src.analytics.turbulence_detector import TurbulenceDetector

class FallDetector:
    def __init__(self):
        self.motion_analyzer = MotionAnalyzer()
        self.turbulence_detector = TurbulenceDetector()
        self.fall_threshold = 0.7
    
    def detect_falls(self, prev_frame, curr_frame):
        falls = []
        try:
            motion_results = self.motion_analyzer.analyze_motion(prev_frame, curr_frame)
            turbulence_results = self.turbulence_detector.detect_turbulence(prev_frame, curr_frame)
            
            for zone in motion_results:
                zone_id = zone.get("zone_id", 0)
                avg_speed = zone.get("avg_speed", 0)
                
                turb = next((t for t in turbulence_results if t.get("zone_id") == zone_id), {})
                turbulence_level = turb.get("turbulence_level", "LOW")
                
                if turbulence_level == "HIGH" and avg_speed < 1.0:
                    falls.append({
                        "zone_id": zone_id,
                        "severity": 0.9,
                        "indicator_type": "high_turbulence_low_speed",
                        "confidence": 0.8
                    })
                elif turbulence_level == "MODERATE" and avg_speed < 0.5:
                    falls.append({
                        "zone_id": zone_id,
                        "severity": 0.6,
                        "indicator_type": "moderate_turbulence_very_low_speed",
                        "confidence": 0.6
                    })
                
                # ARCHITECTURAL FIX: Access dictionary keys correctly instead of using hasattr()
                if 'prev_speed' in zone:
                    speed_drop = zone.get('prev_speed', 0) - avg_speed
                    if speed_drop > 2.0:
                        falls.append({
                            "zone_id": zone_id,
                            "severity": 0.7,
                            "indicator_type": "sudden_speed_drop",
                            "confidence": 0.7
                        })
        except Exception:
            pass
        return falls