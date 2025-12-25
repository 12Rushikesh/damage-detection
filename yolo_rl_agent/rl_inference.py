# rl_inference.py
# ------------------------------------------------------------
# PPO-based bounding box refinement (FINAL, STABLE VERSION)
#
# ✔ Observation size FIXED to 3076 (matches trained PPO)
# ✔ Uses geometry + grayscale crop (no raw RGB)
# ✔ Safe padding / trimming to avoid crashes
# ✔ Thread-safe PPO loading
#
# PPO role:
#   YOLO  -> WHERE
#   PPO   -> HOW MUCH to adjust box
# ------------------------------------------------------------

import numpy as np
import cv2
from typing import List
import threading

# ------------------------------------------------------------
# Optional PPO import
# ------------------------------------------------------------
try:
    from stable_baselines3 import PPO
except Exception:
    PPO = None


# ------------------------------------------------------------
# Globals (cached PPO model)
# ------------------------------------------------------------
_lock = threading.Lock()
_cached_ppo = None
_cached_path = None

EXPECTED_OBS_DIM = 3076   # 🔥 MUST MATCH TRAINING


# ------------------------------------------------------------
# Load PPO model once (thread-safe)
# ------------------------------------------------------------
def _load_ppo(policy_path: str):
    global _cached_ppo, _cached_path

    if PPO is None:
        raise RuntimeError("stable-baselines3 not installed")

    policy_path = str(policy_path)

    with _lock:
        if _cached_ppo is None or _cached_path != policy_path:
            _cached_ppo = PPO.load(policy_path)
            _cached_path = policy_path

    return _cached_ppo


# ------------------------------------------------------------
# Image loader (OpenCV BGR)
# ------------------------------------------------------------
def load_image_bgr(path: str):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img


# ------------------------------------------------------------
# Bounding box utilities
# ------------------------------------------------------------
def clip_box(box, W, H):
    """Clip bbox to image bounds and enforce minimum size"""
    x1 = max(0, min(W - 1, float(box[0])))
    y1 = max(0, min(H - 1, float(box[1])))
    x2 = max(0, min(W - 1, float(box[2])))
    y2 = max(0, min(H - 1, float(box[3])))

    if x2 <= x1 + 1:
        x2 = min(W - 1, x1 + 2)
    if y2 <= y1 + 1:
        y2 = min(H - 1, y1 + 2)

    return [x1, y1, x2, y2]


# ------------------------------------------------------------
# PPO Observation Builder (CRITICAL)
# ------------------------------------------------------------
def build_observation(
    img: np.ndarray,
    box: List[float],
    crop_size=(55, 55),  # 55x55 = 3025 pixels
):
    """
    Build FIXED-SIZE observation vector for PPO.

    Structure:
    - 6 geometry features
    - 3025 grayscale pixels
    - zero padding → EXACTLY 3076
    """

    H, W = img.shape[:2]
    x1, y1, x2, y2 = map(int, box)

    # ----------------------------
    # 1️⃣ Geometry features (6)
    # ----------------------------
    cx = ((x1 + x2) / 2) / W
    cy = ((y1 + y2) / 2) / H
    bw = (x2 - x1) / W
    bh = (y2 - y1) / H
    area = bw * bh
    aspect = bw / (bh + 1e-6)

    geom = np.array(
        [cx, cy, bw, bh, area, aspect],
        dtype=np.float32
    )

    # ----------------------------
    # 2️⃣ Grayscale crop (3025)
    # ----------------------------
    crop = img[max(0, y1):max(y1 + 1, y2),
               max(0, x1):max(x1 + 1, x2)]

    if crop.size == 0:
        gray = np.zeros(crop_size, dtype=np.uint8)
    else:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, crop_size)

    gray = gray.astype(np.float32) / 255.0
    gray_flat = gray.flatten()

    # ----------------------------
    # 3️⃣ Concatenate
    # ----------------------------
    obs = np.concatenate([geom, gray_flat], axis=0)

    # ----------------------------
    # 4️⃣ Enforce EXACT size = 3076
    # ----------------------------
    if obs.shape[0] < EXPECTED_OBS_DIM:
        pad = np.zeros(EXPECTED_OBS_DIM - obs.shape[0], dtype=np.float32)
        obs = np.concatenate([obs, pad], axis=0)
    elif obs.shape[0] > EXPECTED_OBS_DIM:
        obs = obs[:EXPECTED_OBS_DIM]

    return obs.astype(np.float32)


# ------------------------------------------------------------
# Main PPO refinement function
# ------------------------------------------------------------
def refine_boxes(
    image_path: str = None,
    img: np.ndarray = None,
    boxes: List[List[float]] = None,
    policy_path: str = "rl_agent.zip",
    steps: int = 5,
):
    """
    Refine bounding boxes using PPO.

    Args:
        image_path OR img: image source
        boxes: list of [x1,y1,x2,y2]
        policy_path: PPO zip file
        steps: PPO refinement steps per box

    Returns:
        refined_boxes: list of refined boxes
    """

    if boxes is None or len(boxes) == 0:
        return []

    if img is None:
        if image_path is None:
            raise ValueError("Either image_path or img must be provided")
        img = load_image_bgr(image_path)

    H, W = img.shape[:2]
    model = _load_ppo(policy_path)

    refined_boxes = []

    for box in boxes:
        cur = clip_box(box, W, H)

        for _ in range(steps):
            obs = build_observation(img, cur)

            # 🔥 Correct PPO usage (no reshape hacks)
            action, _ = model.predict(obs, deterministic=True)

            # Action interpretation:
            # action ∈ [-1, 1], scaled gently
            scale_x = 0.08 * W
            scale_y = 0.08 * H

            dx1 = float(action[0]) * scale_x
            dy1 = float(action[1]) * scale_y
            dx2 = float(action[2]) * scale_x
            dy2 = float(action[3]) * scale_y

            new_box = [
                cur[0] + dx1,
                cur[1] + dy1,
                cur[2] + dx2,
                cur[3] + dy2,
            ]

            cur = clip_box(new_box, W, H)

        refined_boxes.append(cur)

    return refined_boxes
