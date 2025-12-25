def model_health(metrics):
    """
    Combines metrics into a single health score (0–100)
    """
    score = (
        0.4 * metrics["mAP50"] +
        0.3 * metrics["precision"] +
        0.3 * metrics["recall"]
    )
    return round(score * 100, 2)
