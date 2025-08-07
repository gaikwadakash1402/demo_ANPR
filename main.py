import os
import csv
from datetime import datetime
import cv2
import numpy as np
from ultralytics import YOLO
from detector import PlateDetector
from ocr import PlateOCR
from tracker import CentroidTracker

# COCO class IDs for vehicles: car=2, motorbike=3, bus=5, truck=7
VEHICLE_CLASSES = [2, 3, 5, 7]
CLASS_LABELS = {2: 'car', 3: 'motorbike', 5: 'bus', 7: 'truck'}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Vehicle ALPR: type, ID, and plate extraction")
    parser.add_argument('--source',        type=str,   default='data/Video7.mp4',
                        help='Path to video file or camera index')
    parser.add_argument('--veh_model',     type=str,   default='yolov8n.pt',
                        help='YOLO weights for vehicle detection')
    parser.add_argument('--plate_model',   type=str,   default='best.pt',
                        help='YOLO weights for license plate detection')
    parser.add_argument('--out',           type=str,   default='logs/plates_log.csv',
                        help='Output CSV path')
    parser.add_argument('--max_disappeared',type=int,  default=100,
                        help='Max frames to tolerate disappearance')
    parser.add_argument('--max_distance',  type=int,   default=75,
                        help='Max centroid distance for matching')
    parser.add_argument('--plate_conf_thresh', type=float, default=0.3,
                        help='Min detection confidence for plate boxes')
    parser.add_argument('--ocr_conf_thresh',   type=float, default=0.5,
                        help='Min OCR confidence to accept plate text')
    parser.add_argument('--skip_frames',   type=int,   default=9,
                        help='Run plate detection/OCR every Nth frame (1=every frame)')
    parser.add_argument('--scale',         type=float, default=0.6,
                        help='Scale factor for display window')
    args = parser.parse_args()

    # Initialize models and tracker
    vehicle_model = YOLO(args.veh_model)
    plate_detector = PlateDetector(args.plate_model)
    ocr = PlateOCR(gpu=False)
    tracker = CentroidTracker(maxDisappeared=args.max_disappeared,
                              maxDistance=args.max_distance)

    logged_ids = set()
    plate_texts = {}     # vehicle_id -> text
    plate_bboxes = {}    # vehicle_id -> [x1,y1,x2,y2]
    vehicle_types = {}   # vehicle_id -> type string

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    csv_file = open(args.out, 'w', newline='')
    writer = csv.writer(csv_file)
    writer.writerow(['Vehicle_ID', 'Type', 'Plate_Number', 'Conf_Score'])

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"Error: cannot open {args.source}")
        return

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            # 1. Vehicle detection & tracking
            results = vehicle_model.predict(frame)[0]
            veh_boxes = []
            veh_classes = []
            for *box, conf, cls in results.boxes.data.tolist():
                cls = int(cls)
                if cls in VEHICLE_CLASSES and conf > 0.3:
                    x1, y1, x2, y2 = map(int, box)
                    veh_boxes.append((x1, y1, x2, y2))
                    veh_classes.append(cls)

            objects = tracker.update(veh_boxes)
            centroids = [((x1 + x2)//2, (y1 + y2)//2) for (x1, y1, x2, y2) in veh_boxes]

            # match vehicle IDs to boxes & classes
            matched = {}
            for oid, (cX, cY) in objects.items():
                if centroids:
                    dists = [np.hypot(cX - cx, cY - cy) for (cx, cy) in centroids]
                    best_i = int(np.argmin(dists))
                    matched[oid] = (veh_boxes[best_i], veh_classes[best_i])
                    vehicle_types[oid] = CLASS_LABELS[veh_classes[best_i]]

            # 2. Plate detection & OCR
            for vid, (box, vcls) in matched.items():
                x1, y1, x2, y2 = box
                if vid in logged_ids or frame_idx % args.skip_frames != 0:
                    continue

                # Pad crop by 10%
                w, h = x2 - x1, y2 - y1
                pad_x, pad_y = int(0.1 * w), int(0.1 * h)
                x1p = max(x1 - pad_x, 0)
                y1p = max(y1 - pad_y, 0)
                x2p = min(x2 + pad_x, frame.shape[1])
                y2p = min(y2 + pad_y, frame.shape[0])
                veh_crop = frame[y1p:y2p, x1p:x2p]

                # plate detection with tuned YOLO settings
                pd = plate_detector.model.predict(
                    veh_crop,
                    imgsz=640,
                    conf=args.plate_conf_thresh,
                    iou=0.45
                )[0]
                plates = [(*map(int, box[:4]), float(conf))
                          for *box, conf, cls in pd.boxes.data.tolist()]
                if not plates:
                    continue

                # select the best plate
                px1, py1, px2, py2, pconf = max(plates, key=lambda b: b[4])
                abs_box = [x1p+px1, y1p+py1, x1p+px2, y1p+py2]
                plate_img = frame[abs_box[1]:abs_box[3], abs_box[0]:abs_box[2]]
                text, ocr_conf = ocr.read_text(plate_img)
                if not text or ocr_conf < args.ocr_conf_thresh:
                    continue

                # log result
                writer.writerow([vid,
                                 vehicle_types.get(vid, ''),
                                 text,
                                 f"{ocr_conf:.2f}"])
                logged_ids.add(vid)
                plate_texts[vid] = text
                plate_bboxes[vid] = abs_box

            # 3. Annotations for vehicles
            for vid, (box, _) in matched.items():
                x1, y1, x2, y2 = box
                vtype = vehicle_types.get(vid, '')
                label = f"V{vid}:{vtype}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, label, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            # 4. Annotations for plates
            for vid, box in plate_bboxes.items():
                px1, py1, px2, py2 = box
                text = plate_texts.get(vid, '')
                cv2.rectangle(frame, (px1, py1), (px2, py2), (255,0,0), 2)
                cv2.putText(frame, text, (px1, py1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

            # 5. Display
            display = cv2.resize(frame, (0,0), fx=args.scale, fy=args.scale)
            cv2.imshow('Vehicle ALPR', display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        csv_file.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
