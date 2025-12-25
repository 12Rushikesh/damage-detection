# autonomous_agent_hybrid.py
# Hybrid autonomous agent:
# YOLO -> Qwen-VL supervisor -> PPO learns from Qwen corrections -> YOLO retrains
# Background training (PPO & YOLO) so agent keeps processing images.

import time
import shutil
import json
import subprocess
import threading
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
from PIL import Image
import numpy as np

# local modules
from qwen_client import call_qwen_with_image
from rl_inference import refine_boxes, _load_ppo  # _load_ppo used optionally
# ultralytics optional
try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

# ----------------------------
# CONFIG
# ----------------------------
INCOMING = Path("incoming")
FEEDBACK = Path("feedback")
AUTOFEED = Path("autofeedback")
AUTO_IMG = AUTOFEED / "images"
AUTO_LABELS = AUTOFEED / "labels"
MODELS = Path("models")
YOLO_WEIGHTS = MODELS / "best.pt"
RL_POLICY = Path("rl_agent.zip")
RL_TRAIN_SCRIPT = Path("rl_train.py")
POLL = 4  # seconds
PPO_FEEDBACK_THRESHOLD = 5
YOLO_RETRAIN_THRESHOLD = 20
PPO_TRAINING_STEPS = 200000
YOLO_TRAIN_EPOCHS = 3   # incremental fast retrain
CLASSES = ["dent", "hole", "rust"]

# create folders
for p in [INCOMING, FEEDBACK, AUTO_IMG, AUTO_LABELS, MODELS]:
    p.mkdir(parents=True, exist_ok=True)

# thread-safe flags
_training_lock = threading.Lock()
_ppo_training = False
_yolo_training = False

# ----------------------------
# logging
# ----------------------------
LOG = Path("hybrid_agent.log")
def log(s):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {s}"
    print(line)
    try:
        LOG.write_text((LOG.read_text() + "\n" if LOG.exists() else "") + line)
    except Exception:
        pass

# ----------------------------
# Model manager (loads YOLO once, hot-reload)
# ----------------------------
class ModelManager:
    def __init__(self):
        self.yolo = None
        self.load_yolo()

    def load_yolo(self):
        if YOLO is None:
            log("Ultralytics not installed; YOLO disabled.")
            self.yolo = None
            return
        if YOLO_WEIGHTS.exists():
            try:
                self.yolo = YOLO(str(YOLO_WEIGHTS))
                log(f"Loaded YOLO weights: {YOLO_WEIGHTS}")
            except Exception as e:
                log(f"Failed to load YOLO: {e}")
                self.yolo = None
        else:
            log("YOLO weights not found; YOLO disabled.")
            self.yolo = None

    def detect(self, arr: np.ndarray, conf=0.25) -> List[List[float]]:
        if self.yolo is None:
            return []
        try:
            r = self.yolo.predict(arr, conf=conf)[0]
            boxes = []
            for b in r.boxes:
                try:
                    x1,y1,x2,y2 = map(float, b.xyxy[0])
                except Exception:
                    coords = list(map(float, b.xyxy))
                    x1,y1,x2,y2 = coords[0],coords[1],coords[2],coords[3]
                boxes.append([x1,y1,x2,y2])
            return boxes
        except Exception as e:
            log(f"YOLO detect error: {e}")
            return []

    def hot_reload(self):
        log("Hot reloading YOLO weights...")
        self.load_yolo()

MM = ModelManager()

# ----------------------------
# Helpers
# ----------------------------
def save_autolabel(img_path: Path, ann_boxes: List[List[float]]):
    try:
        pil = Image.open(img_path).convert("RGB")
    except Exception as e:
        log(f"Cannot open {img_path}: {e}")
        return False
    w,h = pil.size
    out_name = img_path.name
    dest_img = AUTO_IMG / out_name
    pil.save(dest_img)
    # write label
    lines = []
    for b in ann_boxes:
        x1,y1,x2,y2 = b
        cx = (x1 + x2) / 2.0 / w
        cy = (y1 + y2) / 2.0 / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    lab = AUTO_LABELS / (Path(out_name).stem + ".txt")
    lab.write_text("\n".join(lines) + ("\n" if lines else ""))
    log(f"Saved auto-label {dest_img} & {lab}")
    return True

def count_feedback():
    return len(list(FEEDBACK.glob("*.json")))  # in our earlier pipeline feedback are jsons, streamlit saves them

def count_autofeedback():
    return len(list(AUTO_LABELS.glob("*.txt")))

# ----------------------------
# Training background workers
# ----------------------------
def ppo_training_worker():
    global _ppo_training
    with _training_lock:
        if _ppo_training:
            log("PPO training already running")
            return
        _ppo_training = True
    try:
        log("Starting PPO background retrain using rl_train.py")
        # build command (adjust arguments to match your rl_train.py)
        cmd = ["python", str(RL_TRAIN_SCRIPT), "--data", str(AUTOFEED), "--timesteps", str(PPO_TRAINING_STEPS), "--save", str(RL_POLICY)]
        # run subprocess
        p = subprocess.run(cmd, check=False)
        if p.returncode == 0:
            log("PPO retrain finished successfully")
        else:
            log(f"PPO retrain exited with code {p.returncode}")
    except Exception as e:
        log(f"PPO retrain failed: {e}")
    finally:
        _ppo_training = False

def yolo_training_worker():
    global _yolo_training
    with _training_lock:
        if _yolo_training:
            log("YOLO training already running")
            return
        _yolo_training = True
    try:
        log("Starting incremental YOLO retrain (fast epochs)")
        if YOLO is None:
            log("Ultralytics not available; skipping YOLO retrain")
            return
        # build minimal data.yaml
        data_yaml = AUTOFEED / "data.yaml"
        if not data_yaml.exists():
            data_yaml.write_text(f"path: {str(AUTOFEED.resolve())}\ntrain: images\nval: images\nnames:\n  0: object\n")
            log("Wrote minimal data.yaml for autofeedback")
        # choose base model
        base = str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else "yolov8n.pt"
        trainer = YOLO(base)
        trainer.train(data=str(data_yaml), epochs=YOLO_TRAIN_EPOCHS, project=str(MODELS / "retrained"), name="autotrain")
        new_best = MODELS / "retrained" / "autotrain" / "weights" / "best.pt"
        if new_best.exists():
            # backup existing
            if YOLO_WEIGHTS.exists():
                bkp = MODELS / "backup" / f"best_{int(time.time())}.pt"
                bkp.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(str(YOLO_WEIGHTS), str(bkp))
                    log(f"Backed up old YOLO to {bkp}")
                except Exception as e:
                    log(f"Failed to backup old YOLO: {e}")
            shutil.copy2(str(new_best), str(YOLO_WEIGHTS))
            log(f"Replaced YOLO weights with {new_best}")
            MM.hot_reload()
        else:
            log("YOLO retrain finished but new best.pt not found")
    except Exception as e:
        log(f"YOLO retrain failed: {e}")
    finally:
        _yolo_training = False

# ----------------------------
# Main processing loop
# ----------------------------
def process_loop():
    log("Hybrid agent started. Watching incoming/")
    while True:
        try:
            files = sorted([p for p in INCOMING.glob("*") if p.is_file()])
            for f in files:
                log(f"Processing {f.name}")
                try:
                    pil = Image.open(f).convert("RGB")
                    arr = np.array(pil)
                except Exception as e:
                    log(f"Failed to open {f}: {e}")
                    try:
                        f.unlink()
                    except Exception:
                        pass
                    continue

                # YOLO detect
                yolo_boxes = MM.detect(arr, conf=0.25)
                log(f"YOLO -> {len(yolo_boxes)} boxes")

                # Query Qwen for corrected boxes
                try:
                    qwen_out = call_qwen_with_image(str(f), yolo_boxes, CLASSES)
                    log(f"Qwen returned {len(qwen_out)} annotations")
                    # convert qwen output to boxes (pixel ints)
                    corrected_boxes = []
                    for item in qwen_out:
                        bbox = item.get("bbox")
                        cls_name = item.get("class")
                        # we map classes to indices; if class not recognized, default 0
                        cls_idx = CLASSES.index(cls_name) if cls_name in CLASSES else 0
                        if bbox and len(bbox) == 4:
                            corrected_boxes.append([int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])])
                except Exception as e:
                    log(f"Qwen supervision failed: {e}")
                    corrected_boxes = yolo_boxes  # fallback

                # If corrected_boxes empty -> treat as "need human" (move to feedback)
                if not corrected_boxes:
                    dest = FEEDBACK / f.name
                    try:
                        shutil.move(str(f), str(dest))
                        log(f"No Qwen boxes => moved to feedback: {dest}")
                    except Exception as e:
                        log(f"Failed to move to feedback: {e}")
                    continue

                # Save auto-labeled image & labels
                ok = save_autolabel(f, corrected_boxes)
                if ok:
                    # remove incoming
                    try:
                        f.unlink()
                    except Exception:
                        pass
                else:
                    # if saving failed, move to feedback
                    try:
                        shutil.move(str(f), str(FEEDBACK / f.name))
                    except Exception:
                        pass

                # trigger PPO retrain if enough feedbacks (we treat feedback jsons; here Qwen automatically produces labels to autofeedback)
                if (not _ppo_training) and count_feedback() >= PPO_FEEDBACK_THRESHOLD:
                    log("Spawning PPO retrain thread")
                    t = threading.Thread(target=ppo_training_worker, daemon=True)
                    t.start()

                # trigger YOLO retrain if enough autofeedback labels
                if (not _yolo_training) and count_autofeedback() >= YOLO_RETRAIN_THRESHOLD:
                    log("Spawning YOLO retrain thread")
                    t2 = threading.Thread(target=yolo_training_worker, daemon=True)
                    t2.start()

            # sleep poll
            time.sleep(POLL)
        except Exception as e:
            log(f"Main loop error: {e}")
            time.sleep(POLL)

# ----------------------------
# Launch
# ----------------------------
if __name__ == "__main__":
    process_loop()
