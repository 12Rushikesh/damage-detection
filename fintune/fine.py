from ultralytics import YOLO
import os

def main():

    # Prevent CUDA fragmentation
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # -------------------------------------
    # Load Previous Best Model
    # -------------------------------------
    model = YOLO(
        r"D:\Rushikesh\project\Dam\runs\container_damage_yolo11m_fresh\weights\best.pt"
    )

    # -------------------------------------
    # Train ONLY on NEW DATASET
    # -------------------------------------
    model.train(
        data=r"E:\dam\New\data.yaml",  # ONLY NEW DATA
        epochs=50,                        # fewer epochs (fine-tune)
        imgsz=640,
        batch=4,
        device=0,

        # Good fine-tuning hyperparameters
        pretrained=True,          # load best.pt
        resume=False,             # MUST be false
        lr0=0.00025,              # lower LR for fine-tune
        lrf=0.01,
        optimizer="AdamW",
        weight_decay=0.0005,

        # Light augmentations only
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
        fliplr=0.5,
        flipud=0.0,
        scale=0.15,

        workers=2,

        project="runs",
        name="container_damage_finetune_new_data",
        exist_ok=True,
    )

    print("\n🔥 Fine-tuning completed!")
    print("🔥 New model saved inside: runs/container_damage_finetune_new_data\n")


if __name__ == "__main__":
    main()
