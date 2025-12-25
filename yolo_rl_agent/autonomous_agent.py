import time
from pathlib import Path
from ultralytics import YOLO
from rl_inference import refine_boxes
import json
from PIL import Image
import numpy as np
import shutil

CLASSES = ["dent", "hole", "rust"]

class AutonomousAgent:

    def __init__(self, incoming_dir="incoming", feedback_dir="feedback", autodir="autofeedback"):
        self.incoming = Path(incoming_dir)
        self.feedback = Path(feedback_dir)
        self.autodir = Path(autodir)
        self.model = YOLO("models/best.pt")

        # create dirs
        self.incoming.mkdir(exist_ok=True)
        self.feedback.mkdir(exist_ok=True)
        (self.autodir / "images").mkdir(parents=True, exist_ok=True)
        (self.autodir / "labels").mkdir(parents=True, exist_ok=True)

    def read_image(self, p):
        img = Image.open(p).convert("RGB")
        return img, np.array(img)

    def detect(self, arr):
        r = self.model.predict(arr, conf=0.25)[0]
        boxes = []
        for b in r.boxes:
            x1,y1,x2,y2 = map(float, b.xyxy[0])
            boxes.append([x1,y1,x2,y2])
        return boxes

    def should_request_human(self, boxes):
        # Rule: ZERO boxes = ask human
        if len(boxes) == 0:
            return True

        # rule: TOO LARGE bounding box = ask human
        for b in boxes:
            if (b[2]-b[0])*(b[3]-b[1]) < 200:  
                return False
        return True

    def save_auto_label(self, img_path, boxes):
        pil = Image.open(img_path).convert("RGB")
        w, h = pil.size
        name = img_path.name

        # save image
        out_img = self.autodir / "images" / name
        pil.save(out_img)

        # save YOLO label
        out_label = self.autodir / "labels" / f"{Path(name).stem}.txt"

        lines = []
        for b in boxes:
            x1,y1,x2,y2 = b
            cx = (x1+x2)/2/w
            cy = (y1+y2)/2/h
            bw = (x2-x1)/w
            bh = (y2-y1)/h
            lines.append(f"0 {cx} {cy} {bw} {bh}")

        out_label.write_text("\n".join(lines))

    def start(self, poll_interval=5):

        print(f"[AGENT] Watching folder: {str(self.incoming.resolve())}")

        while True:
            for file in self.incoming.glob("*"):
                if not file.is_file():
                    continue

                print(f"[AGENT] Processing: {file}")

                pil, arr = self.read_image(file)
                yolo_boxes = self.detect(arr)

                # PPO refine
                if Path("rl_agent.zip").exists():
                    refined = refine_boxes(image_path=str(file), boxes=yolo_boxes, policy_path="rl_agent.zip", steps=5)
                else:
                    refined = yolo_boxes

                # Decide auto or human
                if self.should_request_human(refined):
                    print("[AGENT] Needs human annotation → moved to feedback/")
                    shutil.move(str(file), str(self.feedback / file.name))
                else:
                    print("[AGENT] Auto-labeled ✔")
                    self.save_auto_label(file, refined)
                    file.unlink(missing_ok=True)

            time.sleep(poll_interval)
