import torch
from ultralytics import YOLO
import numpy as np


MODEL_PATH = "models/production/best_v1.pt"


class FeatureExtractor:
    def __init__(self):
        self.model = YOLO(MODEL_PATH)
        self.model.model.eval()

    def extract(self, image_tensor):
        """
        Returns a feature vector for clustering
        """
        with torch.no_grad():
            feats = self.model.model.backbone(image_tensor)
            pooled = feats[-1].mean(dim=[2, 3])
        return pooled.cpu().numpy().flatten()
