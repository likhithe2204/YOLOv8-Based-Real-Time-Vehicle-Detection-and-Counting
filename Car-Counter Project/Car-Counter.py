import numpy as np
from ultralytics import YOLO
import cv2
import cvzone
import math
from sort import *
import time

def apply_congestion_overlay(frame, vehicle_boxes, threshold=5):
    congestion_map = np.zeros_like(frame, dtype=np.uint8)

    for (x, y, w, h) in vehicle_boxes:
        cv2.rectangle(congestion_map, (x, y), (x + w, y + h), (0, 0, 255), -1)

    gray = cv2.cvtColor(congestion_map, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 500:
            x, y, w, h = cv2.boundingRect(cnt)
            vehicle_count = 0
            for (vx, vy, vw, vh) in vehicle_boxes:
                if (vx > x and vx < x + w) and (vy > y and vy < y + h):
                    vehicle_count += 1

            if vehicle_count >= threshold:
                overlay = frame.copy()
                cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 255), -1)
                frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)

    return frame

cap = cv2.VideoCapture("../Videos/cars.mp4")
model = YOLO("../Yolo-Weights/yolov8n.pt")

classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush", "shoe", "fan", "bracelet", "idCard", "watch"
              ]

mask = cv2.imread("Car-CounterMask.png")
mask = cv2.resize(mask, (1280, 720))

tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

limits = [400, 297, 673, 297]
totalCount = []

pTime = 0
heatmap = np.zeros((720, 1280), dtype=np.uint8)

paused = False  # Initialize paused state

while True:
    success, img = cap.read()
    if not success:
        break

    if not paused:
        imgRegion = cv2.bitwise_and(img, mask)
        imgGraphics = cv2.imread("CarCount.png", cv2.IMREAD_UNCHANGED)
        img = cvzone.overlayPNG(img, imgGraphics, (0, 0))

        results = model(imgRegion, stream=True)
        detections = np.empty((0, 5))
        vehicle_boxes = []

        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w, h = x2 - x1, y2 - y1
                conf = math.ceil((box.conf[0] * 100)) / 100
                cls = int(box.cls[0])
                currentClass = classNames[cls]

                if currentClass in ["car", "truck", "bus", "motorbike"] and conf > 0.3:
                    detections = np.vstack((detections, np.array([x1, y1, x2, y2, conf])))
                    vehicle_boxes.append((x1, y1, w, h))

        resultsTracker = tracker.update(detections)
        cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 0, 255), 5)

        for result in resultsTracker:
            x1, y1, x2, y2, id = map(int, result)
            w, h = x2 - x1, y2 - y1
            cx, cy = x1 + w // 2, y1 + h // 2

            cvzone.cornerRect(img, (x1, y1, w, h), l=15, rt=2, colorR=(255, 0, 0))
            cvzone.putTextRect(img, f' {int(id)}', (max(0, x1), max(35, y1)), scale=2, thickness=3, offset=10)
            cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

            if 0 <= cy < 720 and 0 <= cx < 1280:
                heatmap[cy, cx] = min(heatmap[cy, cx] + 5, 255)

            if limits[0] < cx < limits[2] and limits[1] - 15 < cy < limits[1] + 15:
                if totalCount.count(id) == 0:
                    totalCount.append(id)
                    cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 255, 0), 5)

        img = apply_congestion_overlay(img, vehicle_boxes, threshold=2)

        cv2.putText(img, str(len(totalCount)), (255, 100), cv2.FONT_HERSHEY_PLAIN, 5, (50, 50, 255), 8)

        cTime = time.time()
        fps = 1 / (cTime - pTime) if cTime != pTime else 0
        pTime = cTime
        cv2.putText(img, f'FPS: {int(fps)}', (1050, 70), cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 0), 4)

        heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        cv2.imshow("Heatmap", heatmap_color)
        cv2.imshow("ImageRegion", imgRegion)
        cv2.imshow("Image", img)

    key = cv2.waitKey(10)  # 1ms delay to allow for smooth processing

    if key == ord('p'):  # Press 'p' to pause
        paused = not paused  # Toggle the paused state
    elif key == 27:  # ESC key to quit
        break

cap.release()
cv2.destroyAllWindows()
