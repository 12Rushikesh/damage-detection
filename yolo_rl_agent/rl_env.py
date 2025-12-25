"""
Gym environment for bbox refinement.

Observation:
 - flattened resized crop (32x32x3 -> 3072 floats, normalized 0..1)
 - current bbox normalized [x1/w, y1/h, x2/w, y2/h] (4 floats)

So observation shape = (3076,)

Action:
 - 4 continuous values in range [-1,1] representing deltas to apply to bbox in image coordinates:
    dx1 = action[0] * (0.1 * image_width)
    dy1 = action[1] * (0.1 * image_height)
    dx2 = action[2] * (0.1 * image_width)
    dy2 = action[3] * (0.1 * image_height)

Reward:
 - delta IoU = IoU(new_bbox, gt) - IoU(old_bbox, gt)
 - small penalty per step to encourage faster convergence

Episode:
 - max_steps (e.g. 5)
 - ends early if IoU >= 0.95
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from pathlib import Path
from PIL import Image
import cv2
import json
import random
import math

def iou(boxA, boxB):
    # boxes as [x1,y1,x2,y2]
    xa1, ya1, xa2, ya2 = boxA
    xb1, yb1, xb2, yb2 = boxB
    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    areaA = max(0.0, (xa2-xa1)) * max(0.0, (ya2-ya1))
    areaB = max(0.0, (xb2-xb1)) * max(0.0, (yb2-yb1))
    union = areaA + areaB - inter
    if union == 0:
        return 0.0
    return inter / union

def clip_box(box, W, H):
    x1,y1,x2,y2 = box
    x1 = max(0, min(W-1, x1))
    x2 = max(0, min(W-1, x2))
    y1 = max(0, min(H-1, y1))
    y2 = max(0, min(H-1, y2))
    # ensure ordering
    if x2 <= x1 + 1:
        x2 = x1 + 1.0
    if y2 <= y1 + 1:
        y2 = y1 + 1.0
    return [x1,y1,x2,y2]

class BBoxRefineEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self,
                 data_root="autofeedback",
                 max_steps=5,
                 crop_size=(32,32),
                 use_real_preds=False,
                 seed=0):
        super().__init__()
        self.data_root = Path(data_root)
        self.images_dir = self.data_root / "images"
        self.labels_dir = self.data_root / "labels"
        self.max_steps = max_steps
        self.crop_size = crop_size
        self.use_real_preds = use_real_preds  # future: to load predictions
        self.rng = random.Random(seed)

        # observation: flattened crop + 4 normalized bbox coords
        crop_flat = crop_size[0]*crop_size[1]*3
        obs_size = crop_flat + 4
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_size,), dtype=np.float32)

        # action: 4 continuous deltas in [-1,1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        # build dataset index: list of (image_path, list of gt boxes)
        self.dataset = self._load_dataset()
        if len(self.dataset) == 0:
            raise RuntimeError(f"No data found in {self.labels_dir} - run annotations first")

        self.current = None
        self.steps = 0

    def _load_dataset(self):
        dataset = []
        for lab in sorted(self.labels_dir.glob("*.txt")):
            img_name = lab.with_suffix(".jpg").name
            img_path = self.images_dir / img_name
            if not img_path.exists():
                # try png
                img_path = self.images_dir / lab.with_suffix(".png").name
            if not img_path.exists():
                continue
            lines = lab.read_text().strip().splitlines()
            if len(lines) == 0:
                continue
            # lines are YOLO normalized: class cx cy w h
            gts = []
            for L in lines:
                try:
                    toks = L.strip().split()
                    cls = int(toks[0])
                    cx = float(toks[1]); cy = float(toks[2]); bw = float(toks[3]); bh = float(toks[4])
                    W, H = Image.open(img_path).size
                    x1 = (cx - bw/2.0) * W
                    y1 = (cy - bh/2.0) * H
                    x2 = (cx + bw/2.0) * W
                    y2 = (cy + bh/2.0) * H
                    gts.append([x1,y1,x2,y2, cls])
                except Exception:
                    continue
            if len(gts) > 0:
                dataset.append((str(img_path), gts))
        return dataset

    def reset(self, seed=None, options=None):
        # sample random image and one ground-truth box from it
        img_path, gts = self.rng.choice(self.dataset)
        # choose one gt randomly
        gt = self.rng.choice(gts)
        gt_box = gt[:4]
        gt_cls = int(gt[4]) if len(gt) > 4 else 0

        # initial bbox: jitter GT (simulate predicted box)
        W, H = Image.open(img_path).size
        jitter_scale = 0.12  # 12% jitter
        def jitter(box):
            x1,y1,x2,y2 = box
            w = x2-x1; h = y2-y1
            cx = (x1+x2)/2.0; cy = (y1+y2)/2.0
            cx += self.rng.uniform(-jitter_scale, jitter_scale) * W
            cy += self.rng.uniform(-jitter_scale, jitter_scale) * H
            w *= 1.0 + self.rng.uniform(-jitter_scale, jitter_scale)
            h *= 1.0 + self.rng.uniform(-jitter_scale, jitter_scale)
            nx1 = cx - w/2.0; ny1 = cy - h/2.0; nx2 = cx + w/2.0; ny2 = cy + h/2.0
            return clip_box([nx1, ny1, nx2, ny2], W, H)

        init_box = jitter(gt_box)

        self.current = {
            "img_path": img_path,
            "gt": gt_box,
            "cls": gt_cls,
            "cur_box": init_box,
            "W": W, "H": H
        }
        self.steps = 0

        obs = self._make_obs()
        return obs, {}

    def _make_obs(self):
        img = cv2.imread(self.current["img_path"])[:, :, ::-1]  # BGR->RGB
        x1,y1,x2,y2 = self.current["cur_box"]
        W, H = self.current["W"], self.current["H"]
        # expand box slightly to include context
        pad = 0.1
        ex_x1 = max(0, int(x1 - pad * (x2-x1)))
        ex_y1 = max(0, int(y1 - pad * (y2-y1)))
        ex_x2 = min(W-1, int(x2 + pad * (x2-x1)))
        ex_y2 = min(H-1, int(y2 + pad * (y2-y1)))
        crop = img[ex_y1:ex_y2, ex_x1:ex_x2]
        if crop.size == 0:
            # fallback: whole image
            crop = cv2.resize(img, self.crop_size)
        else:
            crop = cv2.resize(crop, self.crop_size)
        crop = crop.astype(np.float32)/255.0
        flat = crop.flatten()  # length crop_size*crop_size*3
        # normalized bbox coords
        norm = np.array([x1/float(W), y1/float(H), x2/float(W), y2/float(H)], dtype=np.float32)
        obs = np.concatenate([flat, norm]).astype(np.float32)
        return obs

    def step(self, action):
        # apply action to current box
        x1,y1,x2,y2 = self.current["cur_box"]
        W, H = self.current["W"], self.current["H"]
        # action in [-1,1], scale to pixels (10% of image dims)
        dx1 = float(action[0]) * 0.10 * W
        dy1 = float(action[1]) * 0.10 * H
        dx2 = float(action[2]) * 0.10 * W
        dy2 = float(action[3]) * 0.10 * H

        new_box = [x1 + dx1, y1 + dy1, x2 + dx2, y2 + dy2]
        new_box = clip_box(new_box, W, H)

        old_iou = iou(self.current["cur_box"], self.current["gt"])
        new_iou = iou(new_box, self.current["gt"])
        reward = new_iou - old_iou
        # small step penalty
        reward -= 0.01

        self.current["cur_box"] = new_box
        self.steps += 1

        done = False
        if new_iou >= 0.95:
            done = True
            reward += 0.5  # bonus for reaching high IoU
        if self.steps >= self.max_steps:
            done = True

        obs = self._make_obs()
        info = {"iou": new_iou}
        return obs, float(reward), done, False, info

    def render(self, mode="human"):
        # optional: return image with box overlay
        img = cv2.imread(self.current["img_path"])[:, :, ::-1]
        x1,y1,x2,y2 = map(int, self.current["cur_box"])
        gt = list(map(int, self.current["gt"]))
        cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.rectangle(img, (gt[0],gt[1]), (gt[2],gt[3]), (255,0,0), 2)
        return img

    def close(self):
        pass
