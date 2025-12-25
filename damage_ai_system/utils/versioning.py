import os
import shutil
from evaluation.validate_model import evaluate



PROD_DIR = "models/production"
ARCHIVE_DIR = "models/archived"

MIN_MAP_IMPROVEMENT = 0.01   # 1% minimum improvement



def get_latest_model(directory):
    models = sorted([f for f in os.listdir(directory) if f.endswith(".pt")])
    return os.path.join(directory, models[-1])


def promote_or_rollback(new_model_path):
    current_model = get_latest_model(PROD_DIR)

    print("🔍 Evaluating current production model...")
    current_metrics = evaluate(current_model)

    print("🔍 Evaluating new candidate model...")
    new_metrics = evaluate(new_model_path)

    print("📊 Comparison:")
    print("Current mAP50:", current_metrics["mAP50"])
    print("New mAP50:", new_metrics["mAP50"])

    if new_metrics["mAP50"] >= current_metrics["mAP50"] + MIN_MAP_IMPROVEMENT:
        print("✅ New model approved for production")

        shutil.move(current_model, os.path.join(ARCHIVE_DIR, os.path.basename(current_model)))
        shutil.move(new_model_path, os.path.join(PROD_DIR, os.path.basename(new_model_path)))

        return True, "Promoted to production"

    else:
        print("❌ New model rejected — rollback activated")
        shutil.move(new_model_path, os.path.join(ARCHIVE_DIR, os.path.basename(new_model_path)))

        return False, "Rolled back due to low performance"
