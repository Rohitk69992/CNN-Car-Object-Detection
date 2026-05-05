# Car Object Detection using YOLOv8

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

---

## Overview
This project implements a **real-time object detection system** using YOLOv8 to detect cars in images.  
The model performs both **classification and localization** by predicting bounding boxes with confidence scores.

---

## Objectives
- Detect and localize cars in images  
- Convert bounding box annotations into YOLO format  
- Train YOLOv8 models with different configurations  
- Compare performance across experiments  

---

##  Models Used
- **YOLOv8n (Nano)** → Fast, lightweight  
- **YOLOv8s (Small)** → Better accuracy, improved localization  

---

## 📂 Dataset

### Columns:
- `image`
- `xmin`, `ymin`, `xmax`, `ymax`

### Dataset Stats:
- Total Images: ~1001  
- Annotated Objects: ~559  
- Train: ~800  
- Validation: ~201  
- Test: ~175  

---

## ⚙️ Data Preprocessing
- Converted:
(xmin, ymin, xmax, ymax)
→ (x_center, y_center, width, height)
- Normalized values (0–1)
- Created YOLO label files (`.txt`)

---

## 📁 Project Structure
```
car-object-detection/
│
├── data/
│ ├── training_images/
│ ├── testing_images/
│ └── train_solution_bounding_boxes.csv
│
├── output_dir/
│ ├── images/
│ │ ├── train/
│ │ └── val/
│ │
│ └── labels/
│ ├── train/
│ └── val/
│
├── runs/
│ └── detect/
│
├── dataset.yaml
├── notebook.ipynb
└── README.md

---

```
##  Training Configurations

###  Experiment 1 (Baseline - CPU)
```python
model = YOLO("yolov8n.pt")
model.train(data="dataset.yaml", epochs=15, imgsz=320, batch=4, device="cpu")
```
### Experiment 2 (YOLOv8n - GPU)
```python
model = YOLO("yolov8n.pt")
model.train(data="dataset.yaml", epochs=20, imgsz=416, batch=8, device=0)
```
### Experiment 3 (YOLOv8s - Best Model)
```
model = YOLO("yolov8s.pt")
model.train(data="dataset.yaml", epochs=50, imgsz=640, batch=8, device=0)
```
RESULTS:
| Model   | mAP50 | mAP50-95 | Precision | Recall |
| ------- | ----- | -------- | --------- | ------ |
| YOLOv8n | ~0.97 | ~0.60    | ~0.93     | ~0.94  |
| YOLOv8s | ~0.98 | ~0.68    | ~0.97     | ~0.97  |

## 🛠️ Tech Stack
- Python  
- PyTorch  
- Ultralytics YOLOv8  
- OpenCV  
- Matplotlib / Seaborn  
- Pandas / NumPy  

---

##  Key Observations
- YOLOv8s outperforms YOLOv8n  
- Larger image size improves detection  
- GPU significantly reduces training time  
- mAP@0.5:0.95 gives better evaluation  

---

##  Limitations
- Single-class detection  
- Limited dataset size  
- Some images contain no objects  

---

##  Future Scope
- Multi-class detection  
- Real-time video processing  
- Deployment on edge devices  
- Model optimization (TensorRT, pruning)  

---

##  References
- Ultralytics YOLOv8 Documentation  
- YOLO Research Papers  
- PyTorch Documentation  
