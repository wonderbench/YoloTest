# YOLO Object Detection

A simplified YOLO (You Only Look Once) object detector implemented in PyTorch.

## Features

- Darknet-style backbone with residual blocks
- Single-scale detection head with anchor boxes
- Non-maximum suppression (NMS)
- COCO 80-class support
- Visualization with bounding boxes and labels

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python yolo_detector.py image.jpg --output result.jpg --conf 0.5
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--weights` | None | Path to pretrained weights (.pt) |
| `--output` | output.jpg | Output image path |
| `--conf` | 0.5 | Confidence threshold |
| `--nms` | 0.4 | NMS IoU threshold |
| `--size` | 416 | Input image size |

## API Usage

```python
from yolo_detector import YOLODetector, draw_detections
import cv2

model = YOLODetector(conf_threshold=0.5)
image = cv2.imread("image.jpg")
detections = model.detect(image)
result = draw_detections(image, detections)
```

---

# YOLO 目标检测

基于 PyTorch 实现的简化版 YOLO (You Only Look Once) 目标检测器。

## 功能特性

- Darknet 风格骨干网络（含残差模块）
- 基于 Anchor 的单尺度检测头
- 非极大值抑制 (NMS)
- 支持 COCO 80 类目标检测
- 检测结果可视化（边界框 + 标签）

## 安装

```bash
pip install -r requirements.txt
```

## 使用方法

```bash
python yolo_detector.py image.jpg --output result.jpg --conf 0.5
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--weights` | 无 | 预训练权重文件路径 (.pt) |
| `--output` | output.jpg | 输出图片路径 |
| `--conf` | 0.5 | 置信度阈值 |
| `--nms` | 0.4 | NMS IoU 阈值 |
| `--size` | 416 | 输入图片尺寸 |

## API 调用

```python
from yolo_detector import YOLODetector, draw_detections
import cv2

model = YOLODetector(conf_threshold=0.5)
image = cv2.imread("image.jpg")
detections = model.detect(image)
result = draw_detections(image, detections)
```
