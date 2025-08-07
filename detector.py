## detector.py
from ultralytics import YOLO

class PlateDetector:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)

    def detect(self, frame):
        results = self.model(frame)[0]
        detections = []
        for r in results.boxes.data.tolist():
            x1, y1, x2, y2, conf, cls = r
            # filter by class if needed
            detections.append((int(x1), int(y1), int(x2), int(y2), float(conf)))
        return detections