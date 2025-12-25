# save as yolo_rl_agent/exploration.py
from pathlib import Path
import numpy as np
import cv2
from stable_baselines3 import PPO
from rl_inference import refine_boxes
from aa_utils import read_image_bgr, clip_box, simple_logger
import random

def propose_with_ppo(image_path, policy_path="rl_agent.zip", tries=8):
    """
    Use PPO policy in 'exploration mode' to propose candidate boxes starting from random seeds.
    Returns list of boxes [x1,y1,x2,y2]
    """
    if not Path(policy_path).exists():
        return []
    img = read_image_bgr(image_path)[:, :, ::-1]  # to RGB
    H, W = img.shape[:2]
    model = PPO.load(policy_path)
    proposals = []
    for t in range(tries):
        # random initial box (small to large)
        w = random.randint(int(0.05*W), int(0.7*W))
        h = random.randint(int(0.05*H), int(0.7*H))
        x1 = random.randint(0, max(0, W - w - 1))
        y1 = random.randint(0, max(0, H - h - 1))
        x2 = x1 + w
        y2 = y1 + h
        cur = [float(x1), float(y1), float(x2), float(y2)]
        # refine with policy for a few steps to move to object-like region
        for _ in range(6):
            # build obs similarly to rl_inference.make_obs_for_box
            from rl_inference import make_obs_for_box
            obs = make_obs_for_box(img, cur)
            action, _ = model.predict(obs, deterministic=False)
            dx1 = float(action[0]) * 0.12 * W
            dy1 = float(action[1]) * 0.12 * H
            dx2 = float(action[2]) * 0.12 * W
            dy2 = float(action[3]) * 0.12 * H
            new_box = [cur[0]+dx1, cur[1]+dy1, cur[2]+dx2, cur[3]+dy2]
            # clip
            new_box = clip_box(new_box, W, H)
            cur = new_box
        proposals.append(cur)
    # deduplicate by IoU threshold
    unique = []
    for b in proposals:
        keep = True
        for u in unique:
            if iou(b, u) > 0.6:
                keep = False; break
        if keep: unique.append(b)
    return unique

def propose_with_heuristic(image_path, max_boxes=4):
    """
    Heuristic proposals using Canny edges + contour bounding boxes.
    Returns top-N boxes by contour area.
    """
    img = read_image_bgr(image_path)
    if img is None:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    # dilate to fill gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    edges = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x,y,w,h = cv2.boundingRect(cnt)
        area = w*h
        if area < 500:  # skip tiny
            continue
        boxes.append((area, [x, y, x+w, y+h]))
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda x: x[0], reverse=True)[:max_boxes]
    return [b for _, b in boxes]

# helper imports
from aa_utils import iou, clip_box

