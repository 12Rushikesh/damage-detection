"""
yolo_retrainer.py

Responsibilities:
- Given a training session folder (created by feedback_to_dataset),
  fine-tune the existing YOLO model (models/yolo11n.pt) using ultralytics API.
- Save the fine-tuned model as models/yolo11n_feedback_{timestamp}.pt

Notes:
- Requires `ultralytics` package (pip install ultralytics). If you use a different training pipeline (PyTorch Lightning, custom), adapt the train() call below.
- The training params are conservative to allow fast iterations; increase epochs/batch size offline.
"""

import logging
from pathlib import Path
import time
import json
import shutil

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
DEFAULT_WEIGHTS = MODELS / "yolo11n.pt"  # change if you want a different base
OUTPUT_PREFIX = "yolo11n_feedback"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Training hyperparams — adapt to your GPU / dataset
TRAIN_CFG = {
    "epochs": 8,
    "batch": 8,
    "imgsz": 640,
    "project": str(MODELS / "feedback_training"),
    "exist_ok": True,
    # add other ultralytics args as needed
}


def fine_tune_session(session_dir: Path, weights: str = None):
    """
    session_dir: path to a folder containing images/ labels/ and data.yaml
    returns path to saved weights or None
    """
    weights = weights or str(DEFAULT_WEIGHTS)
    try:
        from ultralytics import YOLO
    except Exception as e:
        logging.error("ultralytics not installed: %s", e)
        return None

    data_yaml = session_dir / "data.yaml"
    if not data_yaml.exists():
        logging.error("data.yaml not found in %s", session_dir)
        return None

    logging.info("Starting fine-tune using weights=%s on %s", weights, session_dir)
    model = YOLO(weights)
    # Build args: ultralytics' train accepts named args
    try:
        # ultralytics allows: model.train(data=data_yaml, imgsz=..., epochs=...)
        model.train(data=str(data_yaml),
                    epochs=TRAIN_CFG["epochs"],
                    batch=TRAIN_CFG["batch"],
                    imgsz=TRAIN_CFG["imgsz"],
                    project=TRAIN_CFG["project"],
                    exist_ok=TRAIN_CFG.get("exist_ok", True))
    except Exception as e:
        logging.exception("Training failed: %s", e)
        return None

    # ultralytics saves best weights in project dir; find latest checkpoint
    project_dir = Path(TRAIN_CFG["project"])
    if not project_dir.exists():
        logging.warning("Project dir %s not created", project_dir)
        return None

    # Try to find last .pt file in project dir
    ckpts = list(project_dir.rglob("*.pt"))
    if not ckpts:
        logging.warning("No checkpoint found after training")
        return None
    ckpt = sorted(ckpts, key=lambda p: p.stat().st_mtime)[-1]
    ts = int(time.time())
    out_name = MODELS / f"{OUTPUT_PREFIX}_{ts}.pt"
    shutil.copy2(ckpt, out_name)
    logging.info("Saved fine-tuned weights to %s", out_name)
    return out_name


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python yolo_retrainer.py /path/to/session_dir")
        raise SystemExit(1)
    sess = Path(sys.argv[1])
    out = fine_tune_session(sess)
    print("Result:", out)
