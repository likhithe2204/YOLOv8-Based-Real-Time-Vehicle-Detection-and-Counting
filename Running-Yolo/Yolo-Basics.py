from ultralytics import YOLO
import cv2

# nano -> faster
# medium -> a bit slower
# large -> slowest

model = YOLO('../Yolo-Weights/yolov8m.pt')
results = model("Images/bikes.jpg", show=True)
cv2.waitKey(0)
