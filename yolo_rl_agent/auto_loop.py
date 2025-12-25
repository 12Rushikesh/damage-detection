"""AutoRetrainLoop: watches feedback folder and retrains when enough corrections collected."""
import time
import shutil
from pathlib import Path
from typing import List
from feedback_manager import FeedbackManager
from model_manager import YOLOModelManager
import json

class AutoRetrainLoop:
    def __init__(self, model_manager: YOLOModelManager, feedback_manager: FeedbackManager, retrain_min_feedback: int = 20, output_dir: str = "./models/retrained"):
        self.model_manager = model_manager
        self.feedback_manager = feedback_manager
        self.retrain_min_feedback = retrain_min_feedback
        self.output_dir = Path(output_dir)

    def start(self, poll_interval: int = 30):
        print("AutoRetrainLoop started. Poll interval:", poll_interval)
        while True:
            count = self.feedback_manager.count()
            print(f"Feedback count: {count} / {self.retrain_min_feedback}")

            if count >= self.retrain_min_feedback:
                print("Threshold reached → creating dataset from feedback…")
                dataset_yaml = self._build_dataset_from_feedback()
                print("Retraining…")
                self.model_manager.retrain(data_yaml=dataset_yaml, epochs=20, save_dir=str(self.output_dir))
                self._archive_feedback()

            time.sleep(poll_interval)

    def _build_dataset_from_feedback(self) -> str:
        fb_files = self.feedback_manager.list_feedback_files()
        target = Path("autofeedback")
        img_dir = target / "images"
        labels_dir = target / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        from PIL import Image

        for f in fb_files:
            j = json.loads(f.read_text())
            imgp = Path(j["image"])
            if not imgp.exists():
                print("ERROR: Image not found:", imgp)
                continue

            dst_img = img_dir / imgp.name
            shutil.copy(imgp, dst_img)

            # Create YOLO txt label
            w, h = Image.open(dst_img).size
            lines = []

            for box in j.get("corrected", []):
                x1, y1, x2, y2 = box["bbox"]
                cls = box["class"]

                cx = (x1 + x2) / 2.0 / w
                cy = (y1 + y2) / 2.0 / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h

                lines.append(f"{cls} {cx} {cy} {bw} {bh}")

            (labels_dir / (dst_img.stem + ".txt")).write_text("\n".join(lines))

        yaml_path = target / "data.yaml"
        yaml_content = f"""
path: {target.resolve()}
train: images
val: images
names:
  0: object
"""
        yaml_path.write_text(yaml_content)
        return str(yaml_path)

    def _archive_feedback(self):
        archive = Path("feedback_archive")
        archive.mkdir(exist_ok=True)

        for f in self.feedback_manager.list_feedback_files():
            f.rename(archive / f.name)

        print("Feedback archived.")
