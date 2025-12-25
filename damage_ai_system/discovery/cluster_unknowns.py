import numpy as np
from sklearn.cluster import DBSCAN
from utils.safe_json import load_json_safe

MEMORY_FILE = "memory/feedback_buffer.json"

def discover_new_damage():
    feedback = load_json_safe(MEMORY_FILE, default=[])

    if len(feedback) < 20:
        return {}

    unknowns = [
        f for f in feedback
        if f.get("model_confidence", 1.0) < 0.35
        and f.get("iou_gain", 0.0) > 0.2
    ]

    if len(unknowns) < 10:
        return {}

    features = np.random.rand(len(unknowns), 128)
    clusters = DBSCAN(eps=0.5, min_samples=5).fit(features)

    results = {}
    for i, label in enumerate(clusters.labels_):
        if label == -1:
            continue
        results.setdefault(label, []).append(unknowns[i]["image_id"])

    return results
