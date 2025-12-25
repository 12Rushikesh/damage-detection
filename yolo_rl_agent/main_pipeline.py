"""Main pipeline: run inference, collect feedback, trigger auto-retrain."""
import os
import time
from pathlib import Path
from model_manager import YOLOModelManager
from feedback_manager import FeedbackManager
from auto_loop import AutoRetrainLoop

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"
FEEDBACK_DIR = BASE_DIR / "feedback"
RETRAINED_DIR = BASE_DIR / "models" / "retrained"

os.makedirs(FEEDBACK_DIR, exist_ok=True)
os.makedirs(RETRAINED_DIR, exist_ok=True)

def main():
    # 1. Load model
    manager = YOLOModelManager(str(MODEL_PATH))

    # 2. Inference on images in inference_images/
    images_dir = BASE_DIR / "inference_images"
    os.makedirs(images_dir, exist_ok=True)

    print("Running inference on images in:", images_dir)
    for img in images_dir.glob("*.jpg"):
        preds = manager.predict(str(img))
        out_json = BASE_DIR / "predictions" / (img.stem + ".pred.json")
        out_json.parent.mkdir(exist_ok=True)
        manager.save_predictions(preds, str(out_json))
        print(f"Saved predictions -> {out_json}")

    print("Start auto-retrain loop (watching feedback folder)")
    feedback = FeedbackManager(FEEDBACK_DIR)
    auto = AutoRetrainLoop(manager, feedback, retrain_min_feedback=10, output_dir=str(RETRAINED_DIR))

    try:
        auto.start(poll_interval=10)  # check every 10 seconds
    except KeyboardInterrupt:
        print("Stopping auto-retrain loop")

if __name__ == '__main__':
    main()
