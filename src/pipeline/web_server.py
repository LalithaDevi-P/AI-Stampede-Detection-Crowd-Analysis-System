import sys
import os
import cv2
import json
import base64
import asyncio
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse

# Ensure the project root is in the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.pipeline.video_predictor import VideoPredictor

app = FastAPI(title="Stampede AI Command Center")
predictor = VideoPredictor()

# Load Model
try:
    AI_MODEL = joblib.load("models/production_svm_model.pkl")
    AI_SCALER = joblib.load("models/production_scaler.pkl")
    AI_ENCODER = joblib.load("models/final_label_encoder.pkl")
    print("[+] Production AI Brain Loaded Successfully!")
except Exception as e:
    print(f"[-] WARNING: AI Brain missing! Error: {e}")

FRAME_INTERVAL = 15
FRAME_SIZE = (640, 360)

def draw_risk_diagnostics(frame, density_results, bottleneck_results):
    for density in density_results:
        zid = density.get("zone_id")
        occ = density.get("occupancy", 0)
        is_bottleneck = any(b.get("zone_id") == zid for b in bottleneck_results)
        
        color = (0, 255, 0)
        label = ""
        
        if is_bottleneck:
            color = (0, 0, 255)
            label = "BOTTLENECK!"
        elif occ > 40: 
            color = (0, 255, 255)
            label = "DENSE"
        
        if label:
            h, w = frame.shape[:2]
            zone_w, zone_h = w // 4, h // 2
            row, col = (zid - 1) // 4, (zid - 1) % 4
            x1, y1 = col * zone_w, row * zone_h
            cv2.rectangle(frame, (x1, y1), (x1+zone_w, y1+zone_h), color, 3)
            cv2.putText(frame, label, (x1+5, y1+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
    return frame

@app.websocket("/ws/stream")
async def stream_analytics(websocket: WebSocket):
    await websocket.accept()
    data = await websocket.receive_text()
    config = json.loads(data)
    video_path = config.get("video_path", "").strip()
    
    if not os.path.exists(video_path):
        await websocket.send_json({"error": "File not found"})
        await websocket.close()
        return

    cap = cv2.VideoCapture(video_path)
    prediction_history = []
    frame_count = 0
    current_ai_label = "STANDBY"
    current_confidence = 0.0
    current_indices = {}
    zone_alerts = []
    
    density_res, turbulence_res, surge_res = [], [], []
    opposing_res, bottle_res, fallen_boxes = [], [], []
    hazard_score = 0.0
    
    ret, prev_frame = cap.read()
    if not ret:
        await websocket.close()
        return
        
    curr_frame_ml = cv2.resize(prev_frame, FRAME_SIZE)
    prev_frame_physics = curr_frame_ml.copy() 

    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            frame_count += 1
            curr_frame_ml = cv2.resize(frame, FRAME_SIZE)
            
            if frame_count % FRAME_INTERVAL == 0:
                density_res = predictor.density_detector.detect_density(curr_frame_ml)
                turbulence_res = predictor.turbulence_detector.detect_turbulence(prev_frame_physics, curr_frame_ml)
                _, surge_res = predictor.surge_detector.detect_surge(prev_frame_physics, curr_frame_ml)
                opposing_res = predictor.opposing_detector.detect_opposing_flow(prev_frame_physics, curr_frame_ml)
                bottle_res = predictor.bottleneck_detector.detect_bottlenecks(prev_frame_physics, curr_frame_ml)
                hazard_score, fallen_boxes = predictor.fall_detector.detect_falls(curr_frame_ml)
                
                prev_frame_physics = curr_frame_ml.copy()
                
                zone_alerts = []
                try:
                    d_map = {z["zone_id"]: z["density_level"] for z in density_res}
                    t_map = {z["zone_id"]: z["turbulence_level"] for z in turbulence_res}
                    s_map = {z["zone_id"]: z["surge_level"] for z in surge_res}
                    
                    opposing_zones = set()
                    for pair in opposing_res:
                        opposing_zones.add(pair["zone_1"])
                        opposing_zones.add(pair["zone_2"])

                    for z_id in range(1, 9):
                        reasons = []
                        is_threat = False
                        is_zone_dense = d_map.get(z_id) in ["HIGH", "MODERATE"]

                        if d_map.get(z_id) == "HIGH": reasons.append("HIGH Density")
                        if t_map.get(z_id) == "HIGH": reasons.append("HIGH Chaos"); is_threat = True
                        
                        if is_zone_dense:
                            if s_map.get(z_id) in ["SEVERE", "MODERATE"]: reasons.append("Surge Rush"); is_threat = True
                            if z_id in opposing_zones: reasons.append("Opposing Flow"); is_threat = True
                            
                        if any(b.get("zone_id") == z_id for b in bottle_res): reasons.append("Bottleneck Triggered"); is_threat = True

                        if reasons and (is_threat or d_map.get(z_id) == "HIGH"):
                            zone_alerts.append({
                                "zone_id": z_id,
                                "reasons": reasons,
                                "risk": "HIGH"
                            })
                except Exception: pass

                raw_metrics = {
                    "AvgOccupancy": (float(np.mean([z.get("occupancy", 0) for z in density_res])) / 100.0) if density_res else 0.0,
                    "MaxOccupancy": (float(np.max([z.get("occupancy", 0) for z in density_res])) / 100.0) if density_res else 0.0,
                    "HighDensityRatio": sum(1 for z in density_res if z.get("density_level") == "HIGH") / 8.0,
                    "MildSurgeRate": sum(1 for z in surge_res if z.get("surge_level") == "MILD") / 8.0,
                    "ModerateSurgeRate": sum(1 for z in surge_res if z.get("surge_level") == "MODERATE") / 8.0,
                    "SevereSurgeRate": sum(1 for z in surge_res if z.get("surge_level") == "SEVERE") / 8.0,
                    "OpposingRate": min(1.0, len(opposing_res) / 8.0),
                    "AvgVariance": min(1.0, float(np.mean([z.get("variance", 0) for z in turbulence_res])) / 500.0) if turbulence_res else 0.0,
                    "ModerateTurbulenceRate": sum(1 for z in turbulence_res if z.get("turbulence_level") == "MODERATE") / 8.0,
                    "HighTurbulenceRate": sum(1 for z in turbulence_res if z.get("turbulence_level") == "HIGH") / 8.0,
                    "HighBottleneckRate": sum(1 for b in bottle_res if b.get("level") == "HIGH") / 8.0,
                    "ModerateBottleneckRate": sum(1 for b in bottle_res if b.get("level") == "MODERATE") / 8.0,
                    "FallEventRate": hazard_score
                }

                try:
                    feat_vec = np.array([[raw_metrics[k] for k in ['AvgOccupancy', 'MaxOccupancy', 'HighDensityRatio', 'MildSurgeRate', 'ModerateSurgeRate', 'SevereSurgeRate', 'OpposingRate', 'AvgVariance', 'ModerateTurbulenceRate', 'HighTurbulenceRate', 'HighBottleneckRate', 'ModerateBottleneckRate', 'FallEventRate']]])
                    scaled_vec = AI_SCALER.transform(feat_vec)
                    text_label = AI_ENCODER.inverse_transform([AI_MODEL.predict(scaled_vec)[0]])[0]
                    current_confidence = float(np.max(AI_MODEL.predict_proba(scaled_vec)[0])) * 100

                    # 1. THE PEACEFUL CROWD FILTER (Fixes Safe Videos - UNCHANGED)
                    if text_label in ["HIGH", "DENSE"]:
                        if raw_metrics['AvgOccupancy'] < 0.30 and raw_metrics['HighTurbulenceRate'] < 0.10 and raw_metrics['SevereSurgeRate'] < 0.30:
                            text_label = "SAFE"

                    # 2. THE CRITICAL FALL OVERRIDE (Fixes the Theatre Video)
                    is_real_fall = (hazard_score >= 0.5 or len(fallen_boxes) > 0) and (raw_metrics['AvgOccupancy'] > 0.05 or raw_metrics['SevereSurgeRate'] > 0.05)
                    is_massive_surge = raw_metrics['SevereSurgeRate'] > 0.30

                    if is_real_fall or is_massive_surge:
                        current_ai_label = "CRITICAL STAMPEDE"
                        prediction_history = ["CRITICAL"] * 5 
                        
                        if is_real_fall:
                            zone_alerts.insert(0, {"zone_id": "GLOBAL", "reasons": ["FALL DETECTED! CRITICAL STAMPEDE"], "risk": "CRITICAL"})
                        else:
                            zone_alerts.insert(0, {"zone_id": "GLOBAL", "reasons": ["SEVERE SURGE DETECTED!"], "risk": "CRITICAL"})
                    else:
                        prediction_history.append(text_label)
                        current_ai_label = max(set(prediction_history[-5:]), key=prediction_history[-5:].count)

                    if current_ai_label == "SAFE":
                        zone_alerts = []
                    
                    current_indices = raw_metrics
                    
                except Exception as e:
                    print(f"Prediction Error: {e}")

            # UI Frame Drawing
            disp_frame = cv2.resize(curr_frame_ml, (800, 450))
            disp_frame = predictor.zone_manager.draw_zones(disp_frame)
            disp_frame = draw_risk_diagnostics(disp_frame, density_res, bottle_res)
            
            # 🚀 VISUAL HIGHLIGHT FIX: Solid red background with white text for the Fall!
            for (x1, y1, x2, y2) in fallen_boxes:
                # Thicker red box around the person
                cv2.rectangle(disp_frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
                # Solid red background behind the text so it highlights perfectly
                cv2.rectangle(disp_frame, (x1, y1 - 30), (x1 + 330, y1), (0, 0, 255), -1)
                # Bright white text on top of the red background
                cv2.putText(disp_frame, "FALL DETECTED! CRITICAL", (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
            if current_ai_label == "CRITICAL STAMPEDE":
                cv2.putText(disp_frame, "CRITICAL STAMPEDE", (50, 200), cv2.FONT_HERSHEY_DUPLEX, 2, (0, 0, 255), 4)

            for alert in zone_alerts:
                if alert["risk"] == "CRITICAL" and alert["zone_id"] != "GLOBAL":
                    z_id = alert["zone_id"]
                    h, w = disp_frame.shape[:2]
                    zone_w, zone_h = w // 4, h // 2
                    row, col = (z_id - 1) // 4, (z_id - 1) % 4
                    x1, y1 = col * zone_w, row * zone_h
                    
                    cv2.rectangle(disp_frame, (x1, y1), (x1+zone_w, y1+zone_h), (0, 0, 255), 4)
                    cv2.rectangle(disp_frame, (x1, y1 + zone_h//2 - 25), (x1+zone_w, y1 + zone_h//2 + 15), (0, 0, 255), -1)
                    cv2.putText(disp_frame, "STAMPEDE RISK", (x1 + 5, y1 + zone_h//2 + 2), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

            _, buffer = cv2.imencode('.jpg', disp_frame)
            jpg_as_text = base64.b64encode(buffer).decode('utf-8')
            
            await websocket.send_json({
                "frame": jpg_as_text, "prediction": current_ai_label, "confidence": round(current_confidence, 1),
                "indices": {k: round(v, 3) for k, v in current_indices.items()} if current_indices else {}, "alerts": zone_alerts
            })
            await asyncio.sleep(0.033)
            
    except Exception as e:
        print(f"Stream interrupted: {e}")
    finally:
        cap.release()
        await websocket.close()

@app.get("/")
async def get_ui():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read(), status_code=200)

if __name__ == "__main__":
    import uvicorn
    os.makedirs("templates", exist_ok=True)
    uvicorn.run(app, host="127.0.0.1", port=8000)