import cv2
from ultralytics import YOLO

class FallDetector:
    def __init__(self):
        self.model = YOLO('yolov8s-pose.pt')
        self.last_person_count = 0

    def detect_falls(self, frame):
        results = self.model(frame, verbose=False)
        critical_hazard_score = 0.0
        fallen_boxes = []
        current_count = 0

        for result in results:
            if result.keypoints is None or result.keypoints.data is None:
                continue
            
            current_count += len(result.boxes)
            
            for i in range(len(result.boxes)):
                # 🚀 FIX: Lowered confidence to 0.3 so it can see him through the railing!
                if result.boxes.conf[i] < 0.3:
                    continue

                kpts = result.keypoints.data[i] 
                x1, y1, x2, y2 = result.boxes.xyxy[i].cpu().numpy()
                height = y2 - y1
                width = x2 - x1

                is_fallen = False

                if len(kpts) > 12:
                    left_shoulder_vis = kpts[5, 2] > 0.5 and kpts[11, 2] > 0.5
                    right_shoulder_vis = kpts[6, 2] > 0.5 and kpts[12, 2] > 0.5
                    
                    if left_shoulder_vis:
                        if abs(kpts[5, 1] - kpts[11, 1]) < (height * 0.4): is_fallen = True
                    if not is_fallen and right_shoulder_vis:
                        if abs(kpts[6, 1] - kpts[12, 1]) < (height * 0.4): is_fallen = True

                # 🚀 FIX: If he falls horizontally over the rail, his width becomes greater than his height
                if not is_fallen and width > height:
                    is_fallen = True

                if is_fallen:
                    critical_hazard_score = 1.0
                    fallen_boxes.append((int(x1), int(y1), int(x2), int(y2)))
        
        self.last_person_count = current_count
        return critical_hazard_score, fallen_boxes