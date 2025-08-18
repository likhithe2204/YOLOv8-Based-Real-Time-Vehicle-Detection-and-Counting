# 🚗 YOLOv8-Based Real-Time Vehicle Detection and Counting

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/) [![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green)](https://opencv.org/) [![YOLOv8](https://img.shields.io/badge/YOLOv8-latest-orange)](https://github.com/ultralytics/ultralytics) [![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A **high-performance traffic surveillance system** that detects, tracks, and counts vehicles in real-time using YOLOv8 and SORT. Designed for smart city projects, traffic monitoring, and research in autonomous vehicles.

--- 

## 🔥 Features

- Real-time detection of multiple vehicles in video streams.
- Lane-wise vehicle counting for traffic analysis.
- Vehicle tracking across frames using SORT algorithm.
- Works with YOLOv8 small, medium, and large weights.
- Fully modular and easy-to-use Python implementation.
- Optimized for performance with GPU acceleration.

---

## 📂 Project Structure

```
YOLOv8-Based-Real-Time-Vehicle-Detection-and-Counting/
│
├── Yolo-Weights/ # YOLOv8 model weights (.pt)
├── Videos/ # Sample videos for testing
├── main.py # Main detection and counting script
├── requirements.txt # Python dependencies
├── README.md # Project overview
└── .gitignore # Files to ignore in Git
```

---

## 🚀 Installation

1. **Clone the repository**

```bash
git clone https://github.com/likhithe2204/YOLOv8-Based-Real-Time-Vehicle-Detection-and-Counting.git
cd YOLOv8-Based-Real-Time-Vehicle-Detection-and-Counting
```

2. **Set up a virtual environment (recommended)**
   
```bash 
python -m venv venv
source venv/bin/activate       # Linux/Mac
venv\Scripts\activate          # Windows
```

3. **Install dependencies**
   
```bash
pip install -r requirements.txt

```

4. **YOLOv8 Weights**

 The repo contains YOLOv8 weights (yolov8n.pt, yolov8s.pt, yolov8l.pt). Replace or download custom weights if needed.

---

## 🎯 Usage

Run the detection script:

```bash
python main.py --source Videos/traffic.mp4 --weights Yolo-Weights/yolov8n.pt
```
* --source → Path to video or live camera feed
* --weights → Path to YOLOv8 model weights
  
**Output:** Video with detected vehicles, bounding boxes, and lane-wise counts.

---

## 💡 Future Enhancements

* Live camera feed integration.
* Vehicle type classification (car, bus, truck, bike).
* Export traffic data to CSV or database.
* Enhanced GPU optimization for faster inference.
* Dashboard visualization for traffic analytics.

---

## 📝 Acknowledgements

* Ultralytics YOLOv8 for object detection models.
* OpenCV for video processing and visualization.
* SORT algorithm for real-time object tracking.

---

## 🏷️ License

MIT License. See LICENSE for details.

---
