"""
reward_engine.py

Responsibilities:
- Convert feedback records into reward values for RL agent training
- Expose a simple api get_reward_for_feedback(record) -> float

Reward heuristics (configurable):
- correct detection (confirmed) -> +1.0
- wrong detection (false positive) -> -0.5
- missed object -> -1.5
- user-corrected bounding box (teacher signal) -> +2.0

You can tune weights below.
"""

from typing import Dict, Any

# Tunable weights
WEIGHTS = {
    "correct": 1.0,
    "wrong": -0.5,
    "missed": -1.5,
    "teacher_correction": 2.0
}


def get_reward_for_feedback(record: Dict[str, Any]) -> float:
    """
    Accepts a single feedback record and returns a scalar reward.
    If record contains multiple feedback items, we sum them (clamped).
    """
    total = 0.0
    for fb in record.get("feedback", []):
        typ = fb.get("type")
        if typ == "correct":
            total += WEIGHTS["correct"]
        elif typ == "wrong":
            # if corrected_bbox present, consider this a teacher correction with positive reward
            if fb.get("corrected_bbox") or fb.get("corrected_cls"):
                total += WEIGHTS["teacher_correction"]
            else:
                total += WEIGHTS["wrong"]
        elif typ == "missed":
            total += WEIGHTS["missed"]
        else:
            # unknown types are ignored
            continue
    # Optionally clamp reward within a reasonable range
    if total > 5.0:
        total = 5.0
    if total < -5.0:
        total = -5.0
    return total


def batch_rewards(records):
    """
    Returns list of (record, reward) tuples
    """
    out = []
    for r in records:
        out.append((r, get_reward_for_feedback(r)))
    return out


# Quick test harness
if __name__ == "__main__":
    example = {
        "feedback": [
            {"type": "correct", "bbox_idx": 0},
            {"type": "wrong", "bbox_idx": 1},
            {"type": "missed", "cls": "helmet", "bbox": [10, 10, 50, 50]},
            {"type": "wrong", "corrected_bbox": [20, 20, 40, 40], "corrected_cls": "person"}
        ]
    }
    print("Reward:", get_reward_for_feedback(example))
