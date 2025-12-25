from utils.safe_json import load_json_safe
from agent.retrain_policy import retrain_decision

MEMORY_FILE = "memory/feedback_buffer.json"

class LearningAgent:
    def __init__(self):
        self.feedback = load_json_safe(MEMORY_FILE, default=[])

    def think(self):
        decision, reason = retrain_decision(self.feedback)
        return {
            "should_retrain": decision,
            "reason": reason,
            "feedback_count": len(self.feedback)
        }

    def summary(self):
        if not self.feedback:
            return {"samples": 0, "avg_iou_gain": 0.0, "avg_confidence": 0.0}

        avg_iou = sum(f["iou_gain"] for f in self.feedback) / len(self.feedback)
        avg_conf = sum(f["model_confidence"] for f in self.feedback) / len(self.feedback)

        return {
            "samples": len(self.feedback),
            "avg_iou_gain": round(avg_iou, 3),
            "avg_confidence": round(avg_conf, 3)
        }
