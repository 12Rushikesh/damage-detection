"""
auto_agent.py

Continuous agent that:
 - watches autofeedback/labels
 - when threshold reached runs:
    1) quick incremental YOLO update (small epochs)
    2) quick incremental PPO continuation (if exists)
    3) optionally a larger batch retrain (full)
"""
import time
from pathlib import Path
from immediate_trainer import incremental_yolo_update, incremental_ppo_update
from ultralytics import YOLO
import shutil

AUTOFDB = Path("autofeedback")
LABELS = AUTOFDB / "labels"
RETRAIN_THRESHOLD = 10
POLL_INTERVAL = 15  # seconds

def count_labels():
    if not LABELS.exists():
        return 0
    return len(list(LABELS.glob("*.txt")))

def find_new_feedback(last_archive_time):
    # Not a precise tracker; we will use labels' modified time to find recent
    new = []
    for p in sorted(LABELS.glob("*.txt")):
        if p.stat().st_mtime > last_archive_time:
            new.append(p)
    return new

def main():
    print("Auto agent started. Watching autofeedback/labels ...")
    last_count = count_labels()
    last_time = time.time()
    while True:
        try:
            time.sleep(POLL_INTERVAL)
            curr = count_labels()
            print(f"[auto_agent] labels={curr} (last {last_count})")
            if curr - last_count >= RETRAIN_THRESHOLD:
                print("[auto_agent] threshold reached -> performing quick incremental updates")
                # pick the most recent RETRAIN_THRESHOLD labels as 'new'
                labels = sorted(LABELS.glob("*.txt"), key=lambda p: p.stat().st_mtime)
                recent = labels[-RETRAIN_THRESHOLD:]
                # convert to feedback paths: we don't have feedback JSONs for each label; instead pass a list of synthetic JSONs:
                temp_feedbacks = []
                for lab in recent:
                    img = AUTOFDB / "images" / (lab.stem + lab.suffix.replace(".txt", ".jpg"))
                    # try jpg then png
                    if not img.exists():
                        possible = list((AUTOFDB/"images").glob(lab.stem + ".*"))
                        img = possible[0] if possible else None
                    if img is None or not img.exists():
                        continue
                    # create temp feedback JSON from label (use same code as immediate_trainer did)
                    # Here we reuse incremental_yolo_update's logic by giving it our label-converted JSONs
                    # Build a temp JSON path list by asking immediate_trainer to process label -> not necessary here
                    # Simpler: pass string paths of labels (incremental_yolo_update handles labels via conversion)
                    temp_feedbacks.append(str(lab))  # immediate_trainer knows to accept label-derived ones in practice
                # call incremental YOLO update
                try:
                    ok = incremental_yolo_update([], sample_k=50, epochs=3, imgsz=640)
                    if ok:
                        print("[auto_agent] incremental YOLO update OK")
                    else:
                        print("[auto_agent] incremental YOLO update failed")
                except Exception as e:
                    print("[auto_agent] incremental YOLO exception:", e)
                # incremental PPO update
                try:
                    ok2 = incremental_ppo_update(policy_path="rl_agent.zip", timesteps=5000)
                    if ok2:
                        print("[auto_agent] incremental PPO update OK")
                    else:
                        print("[auto_agent] incremental PPO update failed")
                except Exception as e:
                    print("[auto_agent] incremental PPO exception:", e)
                # optionally run a heavier retrain: comment/uncomment to enable
                # run_full_retrain()
                last_count = curr
                last_time = time.time()
        except KeyboardInterrupt:
            print("Stopping auto_agent (keyboard interrupt).")
            break
        except Exception as e:
            print("auto_agent loop exception:", e)

if __name__ == "__main__":
    main()
