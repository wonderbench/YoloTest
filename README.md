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
