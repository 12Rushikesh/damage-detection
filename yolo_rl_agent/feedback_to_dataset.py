"""
feedback_to_dataset.py

Responsibilities:
- Read normalized records in feedback/queue.jsonl
- For each record:
    - If 'wrong' -> store original image + corrected bbox (if provided)
    - If 'missed' -> accept user bbox and create annotation
    - For 'correct' -> create lightweight example for reinforcement weighting or store for negatives
- Produce a mini-dataset inside training_queue/{session_timestamp}/ with:
    - images/
    - labels/    (YOLO txt format: class x_center y_center width height normalized)
    - data.yaml  (Ultralytics-style dataset descriptor)

Assumptions:
- You have a label-to-class-id mapping; adapt CLASS_MAP below
"""

import json
import os
from pathlib import Path
import logging
import shutil
import time
from PIL import Image

ROOT = Path(__file__).resolve().parent
FEEDBACK_QUEUE = ROOT / "feedback" / "queue.jsonl"
TRAINING_QUEUE = ROOT / "training_queue"
IMAGES_ROOT = ROOT / "incoming"  # where original images live
MODELS_DIR = ROOT / "models"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Adapt this map to your project's classes
CLASS_MAP = {
    "person": 0,
    "helmet": 1,
    "car": 2,
    # add more as needed
}


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def load_queue():
    if not FEEDBACK_QUEUE.exists():
        return []
    out = []
    with FEEDBACK_QUEUE.open("r", encoding="utf8") as fh:
        for line in fh:
            try:
                out.append(json.loads(line.strip()))
            except:
                continue
    return out


def remove_processed(n):
    """Simple truncate: we remove first n lines by rewriting the file with the remainder."""
    if not FEEDBACK_QUEUE.exists():
        return
    with FEEDBACK_QUEUE.open("r", encoding="utf8") as fh:
        lines = fh.readlines()
    with FEEDBACK_QUEUE.open("w", encoding="utf8") as fh:
        fh.writelines(lines[n:])


def convert_bbox_to_yolo(bbox, img_w, img_h):
    """
    bbox: [x1,y1,x2,y2] pixel coords
    returns: x_center y_center width height normalized
    """
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = (x2 - x1)
    h = (y2 - y1)
    return cx / img_w, cy / img_h, w / img_w, h / img_h


def make_session_dir():
    ts = int(time.time())
    session = TRAINING_QUEUE / f"session_{ts}"
    ensure_dir(session)
    ensure_dir(session / "images")
    ensure_dir(session / "labels")
    return session


def process_records(records, session_dir: Path):
    """
    records: list of feedback records
    session_dir: Path to store images + labels
    """
    images_out = session_dir / "images"
    labels_out = session_dir / "labels"
    created = 0

    for rec in records:
        img_path = rec.get("image_path")
        if not img_path:
            continue
        # Try to resolve image path relative to project or absolute
        img_path = Path(img_path)
        if not img_path.exists():
            # try incoming folder
            candidate = IMAGES_ROOT / img_path.name
            if candidate.exists():
                img_path = candidate
            else:
                logging.warning("Image not found: %s, skipping", img_path)
                continue

        try:
            img = Image.open(img_path).convert("RGB")
            w, h = img.size
        except Exception as e:
            logging.warning("Failed to open %s: %s", img_path, e)
            continue

        # copy the image into session images folder
        dest_img = images_out / img_path.name
        shutil.copy2(img_path, dest_img)

        # Build label file lines
        label_lines = []
        # Process feedback entries
        for fb in rec.get("feedback", []):
            typ = fb.get("type")
            if typ == "missed":
                cls_name = fb.get("cls") or fb.get("class")
                bbox = fb.get("bbox")
                if not (cls_name and bbox):
                    continue
                cls_id = CLASS_MAP.get(cls_name, None)
                if cls_id is None:
                    logging.info("Unknown class '%s' in feedback; skipping", cls_name)
                    continue
                xcycwh = convert_bbox_to_yolo(bbox, w, h)
                label_lines.append(f"{cls_id} " + " ".join(map(str, xcycwh)))
            elif typ == "wrong":
                # either corrected bbox is provided or user_reference
                corrected = fb.get("corrected_bbox") or fb.get("bbox")
                cls_name = fb.get("corrected_cls") or fb.get("cls") or fb.get("class")
                if not corrected or not cls_name:
                    continue
                cls_id = CLASS_MAP.get(cls_name, None)
                if cls_id is None:
                    continue
                xcycwh = convert_bbox_to_yolo(corrected, w, h)
                label_lines.append(f"{cls_id} " + " ".join(map(str, xcycwh)))
            elif typ == "correct":
                # optionally include the detected bbox as positive example
                bbox_idx = fb.get("bbox_idx")
                dets = rec.get("detected", [])
                if bbox_idx is not None and bbox_idx < len(dets):
                    det = dets[bbox_idx]
                    cls_name = det.get("cls")
                    cls_id = CLASS_MAP.get(cls_name, None)
                    if cls_id is None:
                        continue
                    bbox = det.get("bbox")
                    xcycwh = convert_bbox_to_yolo(bbox, w, h)
                    label_lines.append(f"{cls_id} " + " ".join(map(str, xcycwh)))
            # else: other types ignored for now

        # Write label file if any labels were produced
        if label_lines:
            label_file = labels_out / (img_path.stem + ".txt")
            with label_file.open("w", encoding="utf8") as fh:
                fh.write("\n".join(label_lines) + "\n")
            created += 1

    return created


def build_data_yaml(session_dir: Path):
    # Create a small data.yaml for ultralytics training
    yaml = {
        "path": str(session_dir),  # root for images & labels
        "train": "images",
        "val": "images",  # you can split later; here we reuse
        "names": {v: k for k, v in CLASS_MAP.items()}
    }
    yaml_path = session_dir / "data.yaml"
    yaml_path.write_text(json.dumps(yaml))
    return yaml_path


def run_conversion(max_records=200):
    records = load_queue()
    if not records:
        logging.info("No queued feedback to convert")
        return None

    # process up to max_records
    recs_to_process = records[:max_records]
    session = make_session_dir()
    created = process_records(recs_to_process, session)
    if created:
        build_data_yaml(session)
        # remove processed from queue
        remove_count = len(recs_to_process)
        remove_processed(remove_count)
        logging.info("Created session %s with %d labeled images", session, created)
        return session
    else:
        logging.info("No labels created from feedback")
        return None


if __name__ == "__main__":
    s = run_conversion()
    print("Session:", s)
