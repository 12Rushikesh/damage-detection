"""
nightly_trainer.py

Master automation script for AUTO mode. What it does (loop):

1) Periodically call feedback_collector.collect_once()
2) If feedback queue length >= SAMPLE_THRESHOLD -> convert to dataset (feedback_to_dataset)
3) Call yolo_retrainer to fine-tune model on new session
4) Optionally notify or archive session, push new model into models/ and register it with model_manager.py
5) Compute rewards via reward_engine and enqueue for RL fine-tuning (if rl_train expects a reward file)

This script is conservative and safe by default. Tune SAMPLE_THRESHOLD and intervals below.
"""

import time
import logging
from pathlib import Path
import subprocess
import json
import shutil

ROOT = Path(__file__).resolve().parent
FEEDBACK_DIR = ROOT / "feedback"
QUEUE_FILE = FEEDBACK_DIR / "queue.jsonl"
TRAINING_QUEUE = ROOT / "training_queue"
MODELS = ROOT / "models"
SAMPLE_THRESHOLD = 100   # number of feedback items needed to trigger retrain
CHECK_INTERVAL = 60      # seconds between checks
MIN_SESSION_LABELS = 5   # minimum number of labeled images in a session to train
RL_REWARD_FILE = ROOT / "rl_rewards.jsonl"  # we will append reward lines here

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def count_queue_items():
    if not QUEUE_FILE.exists():
        return 0
    return sum(1 for _ in QUEUE_FILE.open("r", encoding="utf8"))


def run_feedback_collection():
    # call collector as module
    try:
        import feedback_collector
        added = feedback_collector.collect_once()
        return added
    except Exception as e:
        logging.warning("feedback_collector import failed; running as script: %s", e)
        subprocess.run(["python", str(ROOT / "feedback_collector.py")])
        return 0


def convert_feedback_to_dataset():
    try:
        import feedback_to_dataset
        session = feedback_to_dataset.run_conversion(max_records=500)
        return session
    except Exception as e:
        logging.exception("feedback_to_dataset failed: %s", e)
        # fallback to running as subprocess
        try:
            subprocess.run(["python", str(ROOT / "feedback_to_dataset.py")], check=True)
            # attempt to find most recent session
            sessions = sorted(TRAINING_QUEUE.glob("session_*"), key=lambda p: p.stat().st_mtime, reverse=True)
            return sessions[0] if sessions else None
        except Exception as e2:
            logging.exception("Subprocess fallback failed: %s", e2)
            return None


def retrain_yolo(session_dir):
    try:
        import yolo_retrainer
        out = yolo_retrainer.fine_tune_session(session_dir)
        return out
    except Exception as e:
        logging.exception("yolo_retrainer failed: %s", e)
        try:
            subprocess.run(["python", str(ROOT / "yolo_retrainer.py"), str(session_dir)], check=True)
            # try to find latest saved model
            ckpts = sorted(MODELS.glob("yolo11n_feedback_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
            return ckpts[0] if ckpts else None
        except Exception as e2:
            logging.exception("Subprocess fallback for retrain failed: %s", e2)
            return None


def compute_and_publish_rewards(session_dir):
    """
    Use reward_engine to compute rewards for the session's original feedback records,
    append them to RL_REWARD_FILE for later RL training.
    """
    try:
        import feedback_to_dataset, reward_engine
    except Exception as e:
        logging.warning("Missing modules for reward computation: %s", e)
        return 0

    # Heuristic: find all records that were processed in this session by matching timestamps
    # For now, assume there is a session_meta.json produced; otherwise, skip
    session_meta = session_dir / "session_meta.json"
    if session_meta.exists():
        with session_meta.open("r", encoding="utf8") as fh:
            recs = json.load(fh).get("records", [])
    else:
        # fallback: no meta, skip
        logging.info("No session_meta.json found in %s; skipping reward computation", session_dir)
        return 0

    count = 0
    with RL_REWARD_FILE.open("a", encoding="utf8") as fh:
        for r in recs:
            rew = reward_engine.get_reward_for_feedback(r)
            out = {"image_path": r.get("image_path"), "reward": rew, "timestamp": r.get("timestamp")}
            fh.write(json.dumps(out) + "\n")
            count += 1
    logging.info("Appended %d rewards to %s", count, RL_REWARD_FILE)
    return count


def register_new_model(path_to_model):
    """
    If you have a model_manager.py, call its register or update API; otherwise, just log.
    """
    try:
        import model_manager
        if hasattr(model_manager, "register_model"):
            model_manager.register_model(str(path_to_model))
            logging.info("Registered model via model_manager")
            return True
    except Exception as e:
        logging.debug("model_manager.register_model not available: %s", e)
    logging.info("New model available at %s", path_to_model)
    return False


def archive_session(session_dir):
    archive = ROOT / "feedback_archive"
    archive.mkdir(exist_ok=True)
    dest = archive / session_dir.name
    shutil.move(str(session_dir), str(dest))
    logging.info("Archived session %s -> %s", session_dir, dest)


def main_loop():
    logging.info("Starting nightly_trainer main loop (AUTO mode)")
    while True:
        try:
            run_feedback_collection()
            qcount = count_queue_items()
            logging.info("Feedback queue count: %d", qcount)
            if qcount >= SAMPLE_THRESHOLD:
                logging.info("Threshold reached (%d). Converting feedback to dataset...", SAMPLE_THRESHOLD)
                session = convert_feedback_to_dataset()
                if session:
                    # quick check if session has enough labels
                    labels = list(session.glob("labels/*.txt"))
                    if len(labels) >= MIN_SESSION_LABELS:
                        model_path = retrain_yolo(session)
                        if model_path:
                            register_new_model(model_path)
                            # Optionally compute rewards if session_meta produced
                            try:
                                compute_and_publish_rewards(session)
                            except Exception:
                                pass
                            archive_session(session)
                        else:
                            logging.warning("Retraining produced no model; archiving session for inspection")
                            archive_session(session)
                    else:
                        logging.info("Session has only %d labeled images (< %d). Archiving and skipping training.",
                                     len(labels), MIN_SESSION_LABELS)
                        archive_session(session)
                else:
                    logging.info("No session created from conversion")
            else:
                logging.debug("Threshold not reached; sleeping")
        except Exception as e:
            logging.exception("Exception in main loop: %s", e)
        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    # For testing: run single loop iteration then exit
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Run one iteration and exit")
    args = parser.parse_args()

    if args.once:
        run_feedback_collection()
        qcount = count_queue_items()
        print("Queue count:", qcount)
        if qcount >= SAMPLE_THRESHOLD:
            sess = convert_feedback_to_dataset()
            if sess:
                print("Converted session:", sess)
                out = retrain_yolo(sess)
                print("Retrain output:", out)
    else:
        main_loop()
