from ultralytics import YOLO


DATA_YAML = "training/data.yaml"
IMG_SIZE = 640


def evaluate(model_path):
    model = YOLO(model_path)

    metrics = model.val(
        data=DATA_YAML,
        imgsz=IMG_SIZE,
        conf=0.25,
        iou=0.6,
        device=0
    )

    return {
        "mAP50": metrics.box.map50,
        "mAP5095": metrics.box.map,
        "precision": metrics.box.mp,
        "recall": metrics.box.mr
    }
