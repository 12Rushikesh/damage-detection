"""Stores user corrections as JSON and loads them."""
import json
from pathlib import Path
from typing import List, Dict

class FeedbackManager:
    def __init__(self, feedback_dir: str):
        self.dir = Path(feedback_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def add_feedback(self, image_path: str, corrected_boxes: List[Dict], user: str = "anon"):
        import time
        ts = int(time.time() * 1000)
        fname = self.dir / f"feedback_{ts}.json"
        payload = {"image": image_path, "user": user, "corrected": corrected_boxes}
        fname.write_text(json.dumps(payload, indent=2))
        return str(fname)

    def list_feedback_files(self):
        return sorted([p for p in self.dir.glob("*.json")])

    def load_all_feedback(self):
        out = []
        for f in self.list_feedback_files():
            try:
                out.append(json.loads(f.read_text()))
            except:
                pass
        return out

    def count(self):
        return len(self.list_feedback_files())
