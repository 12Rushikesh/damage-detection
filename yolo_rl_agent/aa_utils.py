# save as yolo_rl_agent/aa_utils.py
from pathlib import Path
import cv2
import numpy as np
import time

def read_image_bgr(path):
    """
    Safe image loader (returns BGR image or None)
    """
    p = Path(path)
    if not p.exists():
        print(f"[AA] Image not found: {path}")
        return None
    img = cv2.imread(str(p))
    if img is None:
        print(f"[AA] Failed to read image (cv2 returned None): {path}")
    return img

def clip_box(box, W, H):
    x1, y1, x2, y2 = box
    x1 = max(0, min(W - 1, x1))
    x2 = max(0, min(W - 1, x2))
    y1 = max(0, min(H - 1, y1))
    y2 = max(0, min(H - 1, y2))

    if x2 <= x1 + 1:
        x2 = x1 + 1.0
    if y2 <= y1 + 1:
        y2 = y1 + 1.0

    return [float(x1), float(y1), float(x2), float(y2)]

def area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)

def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    union = area(a) + area(b) - inter

    if union <= 0:
        return 0.0

    return inter / union

def timestamped_name(prefix="img"):
    t = int(time.time() * 1000)
    return f"{prefix}_{t}.jpg"

def simple_logger(msg):
    print(f"[AA] {time.strftime('%Y-%m-%d %H:%M:%S')} - {msg}")
