"""
YOLO (You Only Look Once) Object Detection Implementation

A simplified YOLO-style object detector using PyTorch.
Supports loading pretrained weights and running inference on images.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional


class ConvBlock(nn.Module):
    """Convolutional block: Conv2d + BatchNorm + LeakyReLU."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """Residual block with two convolutional layers."""

    def __init__(self, channels: int):
        super().__init__()
        half = channels // 2
        self.block = nn.Sequential(
            ConvBlock(channels, half, 1),
            ConvBlock(half, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class YOLOBackbone(nn.Module):
    """Darknet-style backbone network for feature extraction."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            ConvBlock(3, 32, 3, padding=1),
            ConvBlock(32, 64, 3, stride=2, padding=1),
            ResidualBlock(64),
            ConvBlock(64, 128, 3, stride=2, padding=1),
            ResidualBlock(128),
            ResidualBlock(128),
            ConvBlock(128, 256, 3, stride=2, padding=1),
            ResidualBlock(256),
            ResidualBlock(256),
            ResidualBlock(256),
            ConvBlock(256, 512, 3, stride=2, padding=1),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ConvBlock(512, 1024, 3, stride=2, padding=1),
            ResidualBlock(1024),
            ResidualBlock(1024),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class YOLOHead(nn.Module):
    """Detection head that outputs bounding boxes, objectness, and class scores."""

    def __init__(self, in_channels: int, num_classes: int, num_anchors: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        out_channels = num_anchors * (5 + num_classes)  # 5 = x, y, w, h, obj
        self.head = nn.Sequential(
            ConvBlock(in_channels, in_channels // 2, 1),
            ConvBlock(in_channels // 2, in_channels, 3, padding=1),
            ConvBlock(in_channels, in_channels // 2, 1),
            ConvBlock(in_channels // 2, in_channels, 3, padding=1),
            nn.Conv2d(in_channels, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class YOLODetector(nn.Module):
    """
    YOLO Object Detector.

    Args:
        num_classes: Number of object classes to detect.
        input_size: Input image size (square).
        anchors: Anchor box dimensions as list of (width, height) tuples.
        conf_threshold: Confidence threshold for filtering detections.
        nms_threshold: IoU threshold for non-maximum suppression.
    """

    COCO_CLASSES = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
        "truck", "boat", "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
        "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
        "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
        "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv",
        "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    ]

    DEFAULT_ANCHORS = [
        (10, 13), (16, 30), (33, 23),
        (30, 61), (62, 45), (59, 119),
        (116, 90), (156, 198), (373, 326),
    ]

    def __init__(
        self,
        num_classes: int = 80,
        input_size: int = 416,
        anchors: Optional[List[Tuple[int, int]]] = None,
        conf_threshold: float = 0.5,
        nms_threshold: float = 0.4,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.input_size = input_size
        self.anchors = anchors or self.DEFAULT_ANCHORS
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        self.backbone = YOLOBackbone()
        self.head = YOLOHead(1024, num_classes, num_anchors=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        raw_output = self.head(features)
        return raw_output

    @torch.no_grad()
    def detect(self, image: np.ndarray) -> List[dict]:
        """
        Run detection on a single image.

        Args:
            image: Input image as numpy array (H, W, C) in BGR format, uint8.

        Returns:
            List of detections, each a dict with keys:
                - bbox: (x1, y1, x2, y2) in pixel coordinates
                - confidence: float
                - class_id: int
                - class_name: str
        """
        self.eval()
        device = next(self.parameters()).device
        tensor = self._preprocess(image).to(device)
        raw = self.forward(tensor)
        predictions = self._decode(raw)
        results = self._nms(predictions)
        return self._scale_to_original(results, image.shape[:2])

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        """Resize and normalize image to model input tensor."""
        import cv2
        resized = cv2.resize(image, (self.input_size, self.input_size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0
        return tensor.unsqueeze(0)

    def _decode(self, raw: torch.Tensor) -> torch.Tensor:
        """Decode raw network output into bounding box predictions."""
        batch, _, grid_h, grid_w = raw.shape
        num_attrs = 5 + self.num_classes
        num_anchors = 3

        pred = raw.view(batch, num_anchors, num_attrs, grid_h, grid_w)
        pred = pred.permute(0, 1, 3, 4, 2).contiguous()

        grid_y, grid_x = torch.meshgrid(
            torch.arange(grid_h, device=raw.device, dtype=torch.float32),
            torch.arange(grid_w, device=raw.device, dtype=torch.float32),
            indexing="ij",
        )

        anchor_set = self.anchors[-3:]  # use last 3 anchors for this scale
        anchor_w = torch.tensor([a[0] for a in anchor_set], device=raw.device, dtype=torch.float32)
        anchor_h = torch.tensor([a[1] for a in anchor_set], device=raw.device, dtype=torch.float32)

        cx = (torch.sigmoid(pred[..., 0]) + grid_x) / grid_w
        cy = (torch.sigmoid(pred[..., 1]) + grid_y) / grid_h
        w = torch.exp(pred[..., 2]) * anchor_w.view(1, -1, 1, 1) / self.input_size
        h = torch.exp(pred[..., 3]) * anchor_h.view(1, -1, 1, 1) / self.input_size
        obj = torch.sigmoid(pred[..., 4])
        cls = torch.sigmoid(pred[..., 5:])

        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        boxes = torch.stack([x1, y1, x2, y2], dim=-1)
        scores = obj.unsqueeze(-1) * cls

        return torch.cat([
            boxes.view(batch, -1, 4),
            scores.view(batch, -1, self.num_classes),
        ], dim=-1)

    def _nms(self, predictions: torch.Tensor) -> List[dict]:
        """Apply confidence filtering and non-maximum suppression."""
        pred = predictions[0]  # single image batch
        results = []

        for cls_id in range(self.num_classes):
            scores = pred[:, 4 + cls_id]
            mask = scores > self.conf_threshold
            if not mask.any():
                continue

            filtered_boxes = pred[mask, :4]
            filtered_scores = scores[mask]

            keep = self._nms_boxes(filtered_boxes, filtered_scores)

            for idx in keep:
                results.append({
                    "bbox": filtered_boxes[idx].cpu().numpy().tolist(),
                    "confidence": filtered_scores[idx].item(),
                    "class_id": cls_id,
                    "class_name": (self.COCO_CLASSES[cls_id]
                                   if cls_id < len(self.COCO_CLASSES)
                                   else str(cls_id)),
                })

        results.sort(key=lambda d: d["confidence"], reverse=True)
        return results

    def _nms_boxes(self, boxes: torch.Tensor, scores: torch.Tensor) -> List[int]:
        """Standard NMS on a single class."""
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort(descending=True)
        keep = []

        while order.numel() > 0:
            i = order[0].item()
            keep.append(i)
            if order.numel() == 1:
                break

            rest = order[1:]
            xx1 = torch.clamp(x1[rest], min=x1[i].item())
            yy1 = torch.clamp(y1[rest], min=y1[i].item())
            xx2 = torch.clamp(x2[rest], max=x2[i].item())
            yy2 = torch.clamp(y2[rest], max=y2[i].item())

            inter = torch.clamp(xx2 - xx1, min=0) * torch.clamp(yy2 - yy1, min=0)
            iou = inter / (areas[i] + areas[rest] - inter)
            order = rest[iou <= self.nms_threshold]

        return keep

    def _scale_to_original(self, detections: List[dict],
                           orig_shape: Tuple[int, int]) -> List[dict]:
        """Scale normalized bbox coords back to original image dimensions."""
        h, w = orig_shape
        for det in detections:
            bx = det["bbox"]
            det["bbox"] = [
                int(bx[0] * w), int(bx[1] * h),
                int(bx[2] * w), int(bx[3] * h),
            ]
        return detections


def draw_detections(image: np.ndarray, detections: List[dict]) -> np.ndarray:
    """Draw bounding boxes and labels on an image."""
    import cv2

    output = image.copy()
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        label = f"{det['class_name']} {det['confidence']:.2f}"
        color = _class_color(det["class_id"])
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(output, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
        cv2.putText(output, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return output


def _class_color(class_id: int) -> Tuple[int, int, int]:
    """Generate a deterministic color for a class ID."""
    np.random.seed(class_id)
    return tuple(int(c) for c in np.random.randint(0, 255, 3))


if __name__ == "__main__":
    import argparse
    import cv2

    parser = argparse.ArgumentParser(description="YOLO Object Detection")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--weights", help="Path to model weights (.pt)")
    parser.add_argument("--output", default="output.jpg", help="Output image path")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--nms", type=float, default=0.4, help="NMS IoU threshold")
    parser.add_argument("--size", type=int, default=416, help="Input size")
    args = parser.parse_args()

    model = YOLODetector(
        input_size=args.size,
        conf_threshold=args.conf,
        nms_threshold=args.nms,
    )

    if args.weights:
        state = torch.load(args.weights, map_location="cpu")
        model.load_state_dict(state)
        print(f"Loaded weights from {args.weights}")

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")

    detections = model.detect(image)
    print(f"Found {len(detections)} objects:")
    for det in detections:
        print(f"  {det['class_name']}: {det['confidence']:.2f} at {det['bbox']}")

    result = draw_detections(image, detections)
    cv2.imwrite(args.output, result)
    print(f"Result saved to {args.output}")
