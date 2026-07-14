import cv2
import numpy as np
import joblib
import os
import argparse
from src.analytics.density_detector import DensityDetector
from src.analytics.surge_detector import SurgeDetector
from src.analytics.opposing_flow_detector import OpposingFlowDetector
from src.analytics.turbulence_detector import TurbulenceDetector
from src.analytics.bottleneck_detector import BottleneckDetector
from src.fall_detection.fall_detector import FallDetector
from src.analytics.zone_manager import ZoneManager
from src.analytics.feature_fusion_engine import FeatureFusionEngine

class VideoPredictor:
    def __init__(self):
        # Load the optimized model components
        self.model = joblib.load("models/production_svm_model.pkl")
        self.scaler = joblib.load("models/production_scaler.pkl")
        self.encoder = joblib.load("models/final_label_encoder.pkl")
        
        # Initialize Detectors
        self.density_detector = DensityDetector()
        self.surge_detector = SurgeDetector()
        self.opposing_detector = OpposingFlowDetector()
        self.turbulence_detector = TurbulenceDetector()
        self.bottleneck_detector = BottleneckDetector()
        self.fall_detector = FallDetector()
        self.zone_manager = ZoneManager()
        self.fusion_engine = FeatureFusionEngine()

    def draw_risk_diagnostics(self, frame, density_results, bottleneck_results):
        """Visualizes which zones are bottlenecks or dense"""
        for density in density_results:
            zid = density.get("zone_id")
            occ = density.get("occupancy", 0)
            is_bottleneck = any(b.get("zone_id") == zid for b in bottleneck_results)
            
            # Diagnostic colors: Red (Bottleneck), Yellow (Dense), Green (Safe)
            color = (0, 255, 0)
            label = ""
            if is_bottleneck:
                color = (0, 0, 255) # Red
                label = "BOTTLENECK!"
            elif occ > 12:
                color = (0, 255, 255) # Yellow
                label = "DENSE"
            
            # Map zone_id (1-8) to visual coordinates
            h, w = frame.shape[:2]
            zone_w, zone_h = w // 4, h // 2
            row, col = (zid - 1) // 4, (zid - 1) % 4
            x1, y1 = col * zone_w, row * zone_h
            
            if label:
                cv2.rectangle(frame, (x1, y1), (x1+zone_w, y1+zone_h), color, 3)
                cv2.putText(frame, label, (x1+5, y1+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame

    def predict(self, video_path):
        cap = cv2.VideoCapture(video_path)
        ret, prev_frame = cap.read()
        if not ret: return
        prev_frame = cv2.resize(prev_frame, (640, 360))

        while True:
            ret, curr_frame = cap.read()
            if not ret: break
            curr_frame = cv2.resize(curr_frame, (640, 360))
            display_frame = curr_frame.copy()

            # 1. Run Detectors
            density_res = self.density_detector.detect_density(curr_frame)
            _, surge_res = self.surge_detector.detect_surge(prev_frame, curr_frame)
            turb_res = self.turbulence_detector.detect_turbulence(prev_frame, curr_frame)
            bottle_res = self.bottleneck_detector.detect_bottlenecks(prev_frame, curr_frame)
            hazard_score, fallen_boxes = self.fall_detector.detect_falls(curr_frame)

            # 2. Draw Diagnostics
            display_frame = self.zone_manager.draw_zones(display_frame) #
            display_frame = self.draw_risk_diagnostics(display_frame, density_res, bottle_res)
            
            # Draw Fall Boxes
            for (x1, y1, x2, y2) in fallen_boxes:
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

            # 3. Fuse Features & Predict
            raw_metrics = {
                "AvgOccupancy": np.mean([z['occupancy'] for z in density_res]),
                "HighDensityRatio": sum(1 for z in density_res if z['occupancy'] > 12) / 8,
                "FallEventRate": hazard_score,
                "MildSurgeRate": sum(1 for z in surge_res if z['surge_level']=='MILD')/8,
                "ModerateSurgeRate": sum(1 for z in surge_res if z['surge_level']=='MODERATE')/8,
                "SevereSurgeRate": sum(1 for z in surge_res if z['surge_level']=='SEVERE')/8,
                "OpposingRate": 0.0, # Simplified for demo
                "AvgVariance": np.mean([z['variance'] for z in turb_res]),
                "ModerateTurbulenceRate": sum(1 for z in turb_res if z['turbulence_level']=='MODERATE')/8,
                "HighTurbulenceRate": sum(1 for z in turb_res if z['turbulence_level']=='HIGH')/8,
                "HighBottleneckRate": sum(1 for b in bottle_res if b['level']=='HIGH')/8,
                "ModerateBottleneckRate": sum(1 for b in bottle_res if b['level']=='MODERATE')/8,
                "AvgSpeedRatio": 1.0
            }
            
            indices = self.fusion_engine.generate_master_indices(raw_metrics)
            feat_vec = np.array([[indices['Density_Index'], indices['Kinetic_Energy_Index'], 
                                  indices['Turbulence_Index'], indices['Critical_Hazard_Index']]])
            
            prediction = self.model.predict(self.scaler.transform(feat_vec))[0]
            label = self.encoder.inverse_transform([prediction])[0]

            # 4. Final Display
            cv2.putText(display_frame, f"STATUS: {label}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 3)
            cv2.imshow("Stampede AI - Diagnostic Mode", display_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'): break
            prev_frame = curr_frame.copy()

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    predictor = VideoPredictor()
    path = input("Enter video path: ").strip()
    predictor.predict(path)