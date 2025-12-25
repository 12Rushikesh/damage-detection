from ultralytics import YOLO
import os
import torch

def main():

    # Prevent CUDA fragmentation
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # ---------------------------
    # Load Base Model (Recommended)
    # ---------------------------
    # yolo11s → Lightweight (good for 6GB)
    # yolo11m → Higher accuracy (recommended if GPU allows)
    
    model = YOLO(r"D:\Rushikesh\project\Dam\runs\container_damage_yolo11m_fresh\weights\last.pt")     # <<--- upgraded from yolo11s for 95%+ accuracy

    # ---------------------------
    # TRAIN FROM SCRATCH
    # ---------------------------
    # DO NOT USE RESUME, DO NOT LOAD last.pt
    # Training starts fresh with your new 19k dataset
    # ---------------------------

    model.train(
        data=r"E:\dam\data.yaml",  # path to dataset config file
        epochs=120,                # increased for higher accuracy
        imgsz=640,                 # larger size → higher accuracy
        batch=4,                   # safe for 6GB GPU
        device=0,

        # ----- Accuracy Boost -----
        optimizer="AdamW",         # better convergence than SGD
        lr0=0.0005,                # stable learning rate for large dataset
        lrf=0.01,                  # slow LR decay → better final accuracy
        weight_decay=0.0005,

        # ----- Augmentations -----
        hsv_h=0.015,               # color variance (safe for damage detection)
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,               # rotation disabled to avoid unrealistic distortions
        translate=0.1,
        scale=0.3,
        shear=0.0,
        perspective=0.0005,
        flipud=0.0,                # container damage should not flip vertically
        fliplr=0.5,                # horizontal flip allowed

        # ----- Dataloading -----
        workers=2,                 # on Windows keep 0, on Linux use 4+
        
        # ----- Logging -----
        project="runs",
        name="container_damage_yolo11m_fresh",
        exist_ok=True,

        # Validate every epoch
        val=True,

        # NOTE: resume must be OFF
        resume=True  # <<--- make sure this is False for fresh training
    )

    print("🔥 TRAINING COMPLETED SUCCESSFULLY!")
    print("🔥 Model saved inside: runs/container_damage_yolo11m_fresh")


# SAFE ENTRY POINT (Windows)
if __name__ == "__main__":
    main()

