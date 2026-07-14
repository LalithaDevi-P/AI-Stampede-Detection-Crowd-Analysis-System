import sys
import os
import cv2
import joblib
import numpy as np

# Force Python to recognize the root project folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.analytics.density_detector import DensityDetector
from src.analytics.surge_detector import SurgeDetector
from src.analytics.opposing_flow_detector import OpposingFlowDetector
from src.analytics.turbulence_detector import TurbulenceDetector
from src.analytics.bottleneck_detector import BottleneckDetector
from src.fall_detection.fall_detector import FallDetector
from src.analytics.zone_manager import ZoneManager

class VideoPredictor:
    def __init__(self):
        # Load the optimized model components
        self.model = joblib.load("models/production_svm_model.pkl")
        self.scaler = joblib.load("models/production_scaler.pkl")
        self.encoder = joblib.load("models/final_label_encoder.pkl")
        
        # Initialize Detectors ONLY (No Fusion Engine!)
        self.density_detector = DensityDetector()
        self.surge_detector = SurgeDetector()
        self.opposing_detector = OpposingFlowDetector()
        self.turbulence_detector = TurbulenceDetector()
        self.bottleneck_detector = BottleneckDetector()
        self.fall_detector = FallDetector()
        self.zone_manager = ZoneManager()

    def process_frame_data(self, prev_frame, curr_frame):
        # 1. Run all physics detectors
        density_res = self.density_detector.detect_density(curr_frame)
        _, surge_res = self.surge_detector.detect_surge(prev_frame, curr_frame)
        turb_res = self.turbulence_detector.detect_turbulence(prev_frame, curr_frame)
        bottle_res = self.bottleneck_detector.detect_bottlenecks(prev_frame, curr_frame)
        opposing_res = self.opposing_detector.detect_opposing_flow(prev_frame, curr_frame)
        
        # Capture Fall Detection (YOLO)
        fall_res = self.fall_detector.detect_falls(curr_frame)
        if isinstance(fall_res, tuple):
            fall_hazard = fall_res[0]
        else:
            fall_hazard = fall_res

        # 2. Compile the exact 13 Raw Features
        # 🚀 FIX: Normalizing live inference data to match the 0.0 - 1.0 training scale
        raw_metrics = {
            "AvgOccupancy": (np.mean([z.get('occupancy', 0) for z in density_res]) / 100.0) if density_res else 0.0,
            "MaxOccupancy": (np.max([z.get('occupancy', 0) for z in density_res]) / 100.0) if density_res else 0.0,
            "HighDensityRatio": sum(1 for z in density_res if z.get('density_level') == 'HIGH') / 8.0,
            "MildSurgeRate": sum(1 for z in surge_res if z.get('surge_level') == 'MILD') / 8.0,
            "ModerateSurgeRate": sum(1 for z in surge_res if z.get('surge_level') == 'MODERATE') / 8.0,
            "SevereSurgeRate": sum(1 for z in surge_res if z.get('surge_level') == 'SEVERE') / 8.0,
            "OpposingRate": len(opposing_res) / 8.0,
            # Normalize variance to a 0-1 scale (assuming typical max variance is around 500)
            "AvgVariance": min(1.0, (np.mean([z.get('variance', 0) for z in turb_res]) / 500.0)) if turb_res else 0.0,
            "ModerateTurbulenceRate": sum(1 for z in turb_res if z.get('turbulence_level') == 'MODERATE') / 8.0,
            "HighTurbulenceRate": sum(1 for z in turb_res if z.get('turbulence_level') == 'HIGH') / 8.0,
            "HighBottleneckRate": sum(1 for b in bottle_res if b.get('level') == 'HIGH') / 8.0,
            "ModerateBottleneckRate": sum(1 for b in bottle_res if b.get('level') == 'MODERATE') / 8.0,
            "FallEventRate": fall_hazard
        }
        
        # 3. Create Feature Vector (13 features)
        feat_vec = np.array([[
            raw_metrics['AvgOccupancy'], raw_metrics['MaxOccupancy'], raw_metrics['HighDensityRatio'],
            raw_metrics['MildSurgeRate'], raw_metrics['ModerateSurgeRate'], raw_metrics['SevereSurgeRate'],
            raw_metrics['OpposingRate'], raw_metrics['AvgVariance'], raw_metrics['ModerateTurbulenceRate'],
            raw_metrics['HighTurbulenceRate'], raw_metrics['HighBottleneckRate'], raw_metrics['ModerateBottleneckRate'],
            raw_metrics['FallEventRate']
        ]])
        
        # 4. Predict via Machine Learning
        prediction = self.model.predict(self.scaler.transform(feat_vec))[0]
        label = self.encoder.inverse_transform([prediction])[0]
        confidence = float(np.max(self.model.predict_proba(self.scaler.transform(feat_vec))[0])) * 100

        zone_alerts = []

        # ========================================================
        # 🚨 USER REQUEST: IMMEDIATE FALL DETECTOR OVERRIDE
        # ========================================================
        if fall_hazard > 0.5:  
            label = "HIGH"  # Instantly force the system to HIGH RISK
            confidence = 99.9
            zone_alerts.append({
                "zone_id": "GLOBAL",
                "risk": "CRITICAL",
                "reasons": ["🚨 FALL DETECTED: IMMINENT STAMPEDE RISK"]
            })

        return label, confidence, raw_metrics, zone_alerts