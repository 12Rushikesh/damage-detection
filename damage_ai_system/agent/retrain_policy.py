def retrain_decision(feedback):
    """
    feedback: list of feedback entries from memory
    Returns: (bool, reason)
    """

    MIN_SAMPLES = 50
    MIN_IOU_GAIN = 0.15
    LOW_CONF_THRESHOLD = 0.4
    REPEAT_ERROR_LIMIT = 5

    if len(feedback) < MIN_SAMPLES:
        return False, f"Not enough samples ({len(feedback)}/{MIN_SAMPLES})"

    avg_iou = sum(f["iou_gain"] for f in feedback) / len(feedback)

    if avg_iou < MIN_IOU_GAIN:
        return False, f"Low IoU gain ({avg_iou:.2f})"

    low_conf = [f for f in feedback if f["model_confidence"] < LOW_CONF_THRESHOLD]

    if len(low_conf) < REPEAT_ERROR_LIMIT:
        return False, "Low confidence errors not frequent enough"

    return True, "Conditions satisfied for retraining"
