"""YOLOModelManager: load YOLO, predict, save predictions, retrain wrapper."""
import json
from ultralytics import YOLO
from pathlib import Path

class YOLOModelManager:
    def __init__(self, model_path: str):
        self.model_path = model_path
        print("Loading YOLO model from:", model_path)
        self.model = YOLO(model_path)

    def predict(self, image_path: str, conf: float = 0.25):
        results = self.model.predict(source=image_path, conf=conf, verbose=False)
        return results[0]

    def save_predictions(self, result, out_json_path: str):
        data = []
        boxes = result.boxes
        for b in boxes:
            xyxy = b.xyxy.cpu().numpy().tolist()[0]
            conf = float(b.conf.cpu().numpy()[0])
            cls = int(b.cls.cpu().numpy()[0])
            data.append({"bbox": xyxy, "conf": conf, "class": cls})
        Path(out_json_path).write_text(json.dumps({"predictions": data}, indent=2))

    def retrain(self, data_yaml: str, epochs: int = 20, save_dir: str = "./models/retrained"):
        save_dir = str(Path(save_dir))
        print(f"Starting retrain: data={data_yaml}, epochs={epochs}, save_dir={save_dir}")
        self.model.train(data=data_yaml, epochs=epochs, project=save_dir, name="autotrain")

        best = Path(save_dir) / "autotrain" / "weights" / "best.pt"
        if best.exists():
            print("Retrained model saved at", best)
            self.model = YOLO(str(best))
            self.model_path = str(best)
        else:
            print("Retrain finished but best.pt not found")
