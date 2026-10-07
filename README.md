# Real-Time Car Object Detection using YOLOv8

> An end-to-end computer vision pipeline for automotive localization and bounding-box detection comparing YOLOv8 Nano and Small architectures trained on GPU.

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=flat&logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-ComputerVision-5C3EE8?style=flat&logo=opencv&logoColor=white)](https://opencv.org/)

[Repository](https://github.com/Rohitk69992/CNN-Car-Object-Detection) • [Architecture](#system-architecture) • [Experiments](#training-configurations--experiments) • [Evaluation](#evaluation--empirical-results) • [Quickstart](#reproduction--setup)

---

## Overview

Accurate vehicle detection and 2D bounding-box localization are foundational capabilities in intelligent transportation systems (ITS), automated toll collection, traffic flow surveillance, and autonomous driving. Achieving reliable detection requires balancing inference latency with high spatial precision across varied lighting and vehicle orientations.

This project implements a complete object detection workflow using **Ultralytics YOLOv8**, fine-tuning and comparing **YOLOv8n (Nano)** and **YOLOv8s (Small)** backbones on a dedicated vehicle localization dataset.

### Pipeline Highlights
1. **Annotation Transformation:** Converts pixel bounding boxes `(xmin, ymin, xmax, ymax)` into normalized YOLO center-coordinate formats `(x_center, y_center, width, height)`.
2. **Multi-Stage Training:** Benchmarks CPU baseline execution against accelerated CUDA execution (NVIDIA RTX 3050).
3. **Resolution & Scale Exploration:** Analyzes model behavior across input resolutions ($320 \times 320$, $416 \times 416$, and $640 \times 640$).
4. **Empirical Evaluation:** Assesses precision, recall, mAP@0.5, and mAP@0.5:0.95 across validation and holdout test imagery.

---

## Key Features

- **Automated Annotation Converter:** Reads tabular CSV ground-truth annotations and programmatically creates normalized YOLO `.txt` label structures.
- **Backbone Comparison:** Direct comparative analysis between lightweight mobile-oriented `YOLOv8n` (3.2M parameters) and higher-capacity `YOLOv8s` (11.2M parameters).
- **GPU Hardware Acceleration:** Trained with mixed-precision on an NVIDIA GeForce RTX 3050 GPU.
- **Comprehensive Detection Metrics:** Evaluates mean Average Precision across intersection-over-union thresholds from 0.5 to 0.95.
- **Inference & Visualization Utilities:** Built-in OpenCV scripts for bounding-box plotting, confidence thresholding, and output rendering.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Dataset & Annotation Preprocessing"]
        A["Image Dataset (.jpg)"]
        B["Tabular Bounding Boxes\ntrain_solution_bounding_boxes.csv"]
        C["Coordinate Normalization\n[xmin, ymin, xmax, ymax] ➔ [xc, yc, w, h]"]
        D["YOLO Format Directory Structure\nimages/train, val & labels/train, val"]
        A --> D
        B --> C
        C --> D
    end

    subgraph Config["Dataset Configuration"]
        E["dataset.yaml\n(nc: 1, names: ['car'])"]
        D --> E
    end

    subgraph Training["Model Training & Exploration"]
        F["YOLOv8n (CPU Baseline)\n320x320, 15 Epochs"]
        G["YOLOv8n (GPU Accelerated)\n416x416, 20 Epochs"]
        H["YOLOv8s (GPU Optimized)\n640x640, 50 Epochs"]
        E --> F
        E --> G
        E --> H
    end

    subgraph Evaluation["Validation & Inference"]
        I["Metrics Evaluation\n(mAP@0.5, mAP@0.5:0.95, Precision, Recall)"]
        J["Inference on Test Images\nmodel.predict(conf=0.25)"]
        K["Annotated Detections (OpenCV/Matplotlib)"]
        H --> I
        H --> J
        J --> K
    end
```

---

## Dataset & Annotation Pipeline

The dataset comprises road and highway camera captures paired with bounding-box ground truth:

### 1. Raw Annotation Schema
Annotations in `train_solution_bounding_boxes (1).csv`:
- `image`: Image file reference (e.g. `vid_4_1000.jpg`).
- `xmin`, `ymin`: Top-left corner coordinates in pixels.
- `xmax`, `ymax`: Bottom-right corner coordinates in pixels.

### 2. Normalization Transformation
YOLO requires normalized center coordinates in the range $[0.0, 1.0]$:
$$\begin{aligned}
x_{\text{center}} &= \frac{x_{\min} + x_{\max}}{2 \cdot W}, \quad &y_{\text{center}} &= \frac{y_{\min} + y_{\max}}{2 \cdot H} \\
w &= \frac{x_{\max} - x_{\min}}{W}, \quad &h &= \frac{y_{\max} - y_{\min}}{H}
\end{aligned}$$
where $W$ and $H$ represent native image dimensions. Label files are written as `<class_id> <x_center> <y_center> <width> <height>` matching `dataset.yaml`:

```yaml
train: output_dir/images/train
val: output_dir/images/val

nc: 1
names: ["car"]
```

---

## Training Configurations & Experiments

Three progressive experiments were conducted to evaluate the trade-off between model capacity, input resolution, and hardware acceleration:

| Configuration | Model Backbone | Hardware Device | Input Resolution | Batch Size | Epochs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Experiment 1 (Baseline)** | YOLOv8n | CPU | $320 \times 320$ | 4 | 15 |
| **Experiment 2 (Intermediate)** | YOLOv8n | NVIDIA RTX 3050 | $416 \times 416$ | 8 | 20 |
| **Experiment 3 (Optimal)** | YOLOv8s | NVIDIA RTX 3050 | $640 \times 640$ | 8 | 50 |

### Training Implementation
```python
from ultralytics import YOLO

# Experiment 3: Optimized YOLOv8s training
model = YOLO("yolov8s.pt")
model.train(
    data="dataset.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    device=0  # CUDA GPU
)
```

---

## Evaluation & Empirical Results

Validation was conducted using the Ultralytics validation engine (`model.val(data="dataset.yaml", split="val")`):

| Model | Resolution | Epochs | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **YOLOv8n** | $416 \times 416$ | 20 | ~0.97 | ~0.60 | ~0.93 | ~0.94 |
| **YOLOv8s** | $640 \times 640$ | 50 | **~0.98** | **~0.68** | **~0.97** | **~0.97** |

### Key Observations
1. **Localization Fidelity at Higher IoU:** Moving from YOLOv8n ($416 \times 416$) to YOLOv8s ($640 \times 640$) increased strict mAP@0.5:0.95 from ~0.60 to ~0.68, demonstrating substantially tighter bounding box alignments.
2. **Resolution Impact:** Scaling input resolution to $640 \times 640$ allowed the model to reliably resolve distant vehicles with small pixel footprints.
3. **Inference Latency:** While YOLOv8s delivers superior localization, YOLOv8n remains viable for edge devices (e.g. Raspberry Pi or Jetson Nano) requiring maximum FPS throughput.

---

## Project Structure

```bash
CNN-Car-Object-Detection/
├── car-object-detection.ipynb           # Complete notebook: EDA, formatting, training, validation
├── dataset.yaml                         # YOLO dataset descriptor (paths, class count, class names)
├── train_solution_bounding_boxes (1).csv # Ground truth bounding box annotations
└── README.md
```

---

## Reproduction & Setup

### Prerequisites
- Python 3.10 or 3.11
- CUDA-compatible GPU (recommended for training; CPU supported for inference)

### 1. Clone the Repository
```bash
git clone https://github.com/Rohitk69992/CNN-Car-Object-Detection.git
cd CNN-Car-Object-Detection
```

### 2. Install Required Packages
```bash
pip install ultralytics torch torchvision opencv-python pandas matplotlib seaborn
```

### 3. Run Inference on Test Images
```python
from ultralytics import YOLO

# Load trained model weights
model = YOLO("runs/detect/train/weights/best.pt")

# Predict on a test image directory
results = model.predict(
    source="path/to/test_images",
    save=True,
    conf=0.25
)
```

---

## Technical Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.11 | Core scripting and pipeline orchestration |
| **Deep Learning Framework** | PyTorch | Underlying tensor computation and CUDA acceleration |
| **Object Detection Library** | Ultralytics YOLOv8 | YOLOv8 architecture, loss functions, anchor-free detection head |
| **Image Processing** | OpenCV (`cv2`) | Image reading, bounding-box drawing, color conversions |
| **Data Manipulation** | Pandas, NumPy | Annotation parsing and coordinate transformation |
| **Visualization** | Matplotlib, Seaborn | Training loss curves and detection visualization |

---

## Limitations & Future Scope

- **Single-Class Restriction:** The current dataset models exclusively one class (`car`); expanding to pedestrian, motorcycle, and truck classes would broaden urban traffic utility.
- **Extreme Weather / Occlusion:** Detection degraded under severe occlusion or low-light conditions; future work could incorporate synthetic haze/rain data augmentation.
- **Edge Deployment:** Exporting trained weights to ONNX or TensorRT formats (`model.export(format='engine')`) for low-latency embedded deployment.

---

## Author

**Rohit K.**  
*AI & Data Science Student*  
GitHub: [@Rohitk69992](https://github.com/Rohitk69992)
