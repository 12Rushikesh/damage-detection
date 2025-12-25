def class_drift(metrics):
    """
    Extract per-class performance (YOLO provides this internally)
    """
    drift = {}
    for i, cls in enumerate(metrics.box.names):
        drift[cls] = {
            "precision": metrics.box.p[i],
            "recall": metrics.box.r[i]
        }
    return drift
