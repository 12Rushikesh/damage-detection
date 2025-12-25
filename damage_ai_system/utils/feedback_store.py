import json
import os
import uuid
from datetime import datetime
from utils.iou import compute_iou
from PIL import Image


MEMORY_FILE = "memory/feedback_buffer.json"
FEEDBACK_IMG_DIR = "data/feedback_images"
LABEL_DIR = "data/labels/corrected"


os.makedirs(FEEDBACK_IMG_DIR, exist_ok=True)
os.makedirs(LABEL_DIR, exist_ok=True)


def save_yolo_label(label_path, boxes, img_w, img_h, class_id=0):
    """
    YOLO format:
    class cx cy w h   (normalized)
    """
    with open(label_path, "w") as f:
        for box in boxes:
            x1, y1, x2, y2 = box
            cx = ((x1 + x2) / 2) / img_w
            cy = ((y1 + y2) / 2) / img_h
            w = (x2 - x1) / img_w
            h = (y2 - y1) / img_h
            f.write(f"{class_id} {cx} {cy} {w} {h}\n")


def append_feedback(
    image_pil,
    predicted_boxes,
    user_boxes,
    model_confidence,
    damage_type="unknown"
):
    """
    Main entry used by Streamlit app
    """

    image_id = str(uuid.uuid4())[:8]
    timestamp = datetime.utcnow().isoformat()

    # Save image
    img_path = os.path.join(FEEDBACK_IMG_DIR, f"{image_id}.jpg")
    image_pil.save(img_path)

    img_w, img_h = image_pil.size

    # Save corrected YOLO label
    label_path = os.path.join(LABEL_DIR, f"{image_id}.txt")
    save_yolo_label(label_path, user_boxes, img_w, img_h)

    # Compute IoU improvement
    iou_gain = 0.0
    if predicted_boxes and user_boxes:
        iou_gain = compute_iou(predicted_boxes[0], user_boxes[0])

    feedback_entry = {
        "image_id": image_id,
        "timestamp": timestamp,
        "model_confidence": model_confidence,
        "pred_boxes": predicted_boxes,
        "user_boxes": user_boxes,
        "iou_gain": round(iou_gain, 4),
        "damage_type": damage_type,
        "image_path": img_path,
        "label_path": label_path
    }

    # Append to memory
    with open(MEMORY_FILE, "r+") as f:
        data = json.load(f)
        data.append(feedback_entry)
        f.seek(0)
        json.dump(data, f, indent=2)

    return feedback_entry
