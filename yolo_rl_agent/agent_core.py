# save as yolo_rl_agent/agent_core.py
import time
from pathlib import Path
from ultralytics import YOLO
import numpy as np
from feedback_manager import FeedbackManager
from immediate_trainer import incremental_yolo_update, incremental_ppo_update
from exploration import propose_with_ppo, propose_with_heuristic
from aa_utils import read_image_bgr, iou, timestamped_name, simple_logger
from rl_inference import refine_boxes
import shutil
import json

class AutonomousAgent:
    """
    High-level autonomous agent. Monitors incoming images folder and makes decisions:
      - run YOLO
      - run PPO refinement (if available)
      - if YOLO fails, run exploration (PPO or heuristic)
      - auto-save feedback and incremental retrain
      - batch retrain when enough new samples accumulate
    """

    def __init__(self,
                 incoming_dir="incoming",
                 feedback_dir="feedback",
                 autodir="autofeedback",
                 model_path="models/best.pt",
                 policy_path="rl_agent.zip",
                 retrain_threshold=10,
                 min_confidence=0.25,
                 high_confidence=0.7):
        self.incoming_dir = Path(incoming_dir)
        self.feedback_dir = Path(feedback_dir)
        self.autodir = Path(autodir)
        self.model_path = Path(model_path)
        self.policy_path = Path(policy_path)
        self.retrain_threshold = retrain_threshold
        self.min_confidence = min_confidence
        self.high_confidence = high_confidence

        self.incoming_dir.mkdir(exist_ok=True, parents=True)
        self.feedback_dir.mkdir(exist_ok=True, parents=True)
        self.autodir.mkdir(exist_ok=True, parents=True)
        (self.autodir / "images").mkdir(parents=True, exist_ok=True)
        (self.autodir / "labels").mkdir(parents=True, exist_ok=True)

        self.fb_mgr = FeedbackManager(str(self.feedback_dir))
        self.model = None
        self.reload_model()

    def reload_model(self):
        if self.model_path.exists():
            try:
                self.model = YOLO(str(self.model_path))
                simple_logger(f"Loaded YOLO model: {self.model_path}")
            except Exception as e:
                simple_logger(f"Failed loading YOLO model: {e}")
                self.model = None
        else:
            simple_logger("YOLO model not found.")
            self.model = None

    def detect_yolo(self, img_path, conf_thresh=0.25):
        """
        return list of boxes and list of confidences: [(x1,y1,x2,y2), ...], [conf,...]
        """
        if self.model is None:
            self.reload_model()
            if self.model is None:
                return [], []
        results = self.model.predict(str(img_path), conf=conf_thresh, verbose=False)[0]
        boxes = []
        confs = []
        for b in results.boxes:
            xy = list(map(float, b.xyxy[0]))
            conf = float(b.conf.cpu().numpy()[0]) if hasattr(b, "conf") else 1.0
            boxes.append(xy)
            confs.append(conf)
        return boxes, confs

    def refine_with_ppo(self, img_path, boxes):
        if self.policy_path.exists():
            try:
                refined = refine_boxes(str(img_path), boxes, policy_path=str(self.policy_path), steps=5)
                return refined
            except Exception as e:
                simple_logger(f"PPO refine failed: {e}")
                return boxes
        else:
            # no ppo policy
            return boxes

    def explore_and_propose(self, img_path, existing_boxes):
        """
        Called when YOLO returns nothing or low confidence. Try PPO-based exploration first,
        otherwise fallback to heuristic proposals (edge contours, saliency).
        Return proposed boxes list.
        """
        # try PPO exploration
        if self.policy_path.exists():
            try:
                props = propose_with_ppo(img_path, policy_path=str(self.policy_path), tries=6)
                if props:
                    simple_logger(f"PPO exploration produced {len(props)} boxes")
                    return props
            except Exception as e:
                simple_logger(f"PPO exploration error: {e}")

        # fallback heuristic
        props = propose_with_heuristic(img_path, max_boxes=4)
        simple_logger(f"Heuristic exploration produced {len(props)} boxes")
        return props

    def save_feedback_from_annotation(self, image_path, corrected_boxes):
        """
        Save feedback JSON via FeedbackManager and also copy to autofeedback images/labels.
        corrected_boxes: list of {"bbox":[x1,y1,x2,y2], "class":int}
        """
        fpath = self.fb_mgr.add_feedback(str(image_path), corrected_boxes, user="autonomous_agent")
        simple_logger(f"Saved feedback json: {fpath}")

        # copy image into autofeedback/images and create YOLO .txt label
        dst_img = (self.autodir / "images" / Path(image_path).name)
        shutil.copy(image_path, dst_img)
        # write label
        W, H = read_image_bgr(image_path).shape[1], read_image_bgr(image_path).shape[0]
        lines = []
        for ann in corrected_boxes:
            x1,y1,x2,y2 = ann["bbox"]
            cls = int(ann.get("class", 0))
            cx = (x1 + x2) / 2.0 / W
            cy = (y1 + y2) / 2.0 / H
            bw = (x2 - x1) / W
            bh = (y2 - y1) / H
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        lab_path = self.autodir / "labels" / (dst_img.stem + ".txt")
        lab_path.write_text("\n".join(lines) + ("\n" if lines else ""))
        # update data.yaml
        (self.autodir / "data.yaml").write_text(f"path: {str(self.autodir.resolve())}\ntrain: images\nval: images\nnc: 3\nnames: ['dent','hole','rust']\n")
        return fpath

    def decide_and_act(self, img_path):
        """
        Single-image decision pipeline:
         - run YOLO
         - if high confidence -> accept (and optionally save if configured)
         - if low/none -> use PPO refine or exploration to propose boxes
         - save feedback automatically for proposed corrections
         - trigger small incremental updates if enabled
        """
        simple_logger(f"Processing {img_path}")
        boxes, confs = self.detect_yolo(img_path, conf_thresh=self.min_confidence)
        # if there are boxes and mean confidence high -> use refined boxes
        if boxes and np.mean(confs) >= self.high_confidence:
            simple_logger(f"YOLO confident (mean_conf={np.mean(confs):.3f}) using YOLO boxes")
            # refine via PPO if available, else leave
            refined = self.refine_with_ppo(img_path, boxes)
            # optionally auto-save confident predictions as pseudo-labels (configurable)
            # We'll save them as feedback for future training if they pass high_confidence
            corrected = [{"bbox": [float(x1), float(y1), float(x2), float(y2)], "class": 0} for (x1,y1,x2,y2) in refined]
            self.save_feedback_from_annotation(img_path, corrected)
            return {"mode":"yolo_confident", "boxes": refined}
        # If YOLO has boxes but not confident -> try PPO refine and assess improvement
        if boxes and np.mean(confs) >= self.min_confidence:
            simple_logger(f"YOLO weak: mean_conf={np.mean(confs):.3f} → trying PPO refine")
            refined = self.refine_with_ppo(img_path, boxes)
            # if refined differs, save corrected as candidate feedback for retrain
            corrected = [{"bbox":[float(x1),float(y1),float(x2),float(y2)], "class":0} for (x1,y1,x2,y2) in refined]
            self.save_feedback_from_annotation(img_path, corrected)
            return {"mode":"yolo_refined", "boxes": refined}
        # If YOLO empty or very low confidence -> exploration
        simple_logger("YOLO failed or very low confidence -> running exploration")
        proposals = self.explore_and_propose(img_path, boxes)
        if not proposals:
            simple_logger("No proposals from exploration. Skipping.")
            return {"mode":"no_proposal", "boxes": []}
        # Save proposals as feedback (these are weak pseudo-labels). We can mark them as 'auto' so human can review later.
        corrected = [{"bbox":[float(x1),float(y1),float(x2),float(y2)], "class":0} for (x1,y1,x2,y2) in proposals]
        self.save_feedback_from_annotation(img_path, corrected)
        return {"mode":"explore_proposed", "boxes": proposals}

    def run_loop(self, poll_interval=8):
        """
        Main loop: process any files in incoming_dir. Moves processed into processed/ archive.
        After N new labels appear in autodir/labels — trigger quick incremental updates and a full batch retrain.
        """
        processed_dir = self.incoming_dir / "processed"
        processed_dir.mkdir(exist_ok=True)
        while True:
            files = list(self.incoming_dir.glob("*.*"))
            files = [p for p in files if p.is_file() and p.parent.name != "processed"]
            if not files:
                time.sleep(poll_interval)
                continue
            for f in files:
                try:
                    res = self.decide_and_act(str(f))
                    simple_logger(f"Action result: {res['mode']} produced {len(res['boxes'])} boxes")
                except Exception as e:
                    simple_logger(f"decide_and_act error: {e}")
                # move file to processed archive
                dst = processed_dir / f.name
                f.rename(dst)
            # After processing batch, check if we should retrain
            label_count = len(list((self.autodir / "labels").glob("*.txt")))
            simple_logger(f"autofeedback label count = {label_count}")
            if label_count >= self.retrain_threshold:
                simple_logger("Threshold reached: running incremental updates then batch retrain")
                try:
                    # 1) quick incremental YOLO
                    incremental_yolo_update([], sample_k=50, epochs=3, imgsz=640)
                    # 2) incremental PPO (if rl model exists)
                    if self.policy_path.exists():
                        incremental_ppo_update(policy_path=str(self.policy_path), timesteps=10000)
                    # 3) optionally call a heavier batch retrain (left as manual or separate scheduled job)
                except Exception as e:
                    simple_logger(f"Retrain exception: {e}")
            # sleep a bit
            time.sleep(poll_interval)
