# start_everything.py
# ONE-COMMAND launcher for entire YOLO + RLHF AI system
# Designed for VS Code environment

import subprocess
import sys
import time
import threading
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable  # VERY IMPORTANT: same Python as VS Code

# Scripts
STREAMLIT_APP = ROOT / "app_streamlit.py"
AGENT_SCRIPT = ROOT / "autonomous_agent_hybrid.py"
COLLECTOR_SCRIPT = ROOT / "feedback_collector.py"
TRAINER_SCRIPT = ROOT / "nightly_trainer.py"

logging.basicConfig(
    filename="start_everything.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

def run_process(cmd, name):
    logging.info(f"Starting {name}")
    return subprocess.Popen([PY] + cmd)

def streamlit_runner():
    logging.info("Starting Streamlit UI")
    subprocess.Popen(
        [PY, "-m", "streamlit", "run", str(STREAMLIT_APP)],
        cwd=str(ROOT)
    )

def agent_runner():
    while True:
        logging.info("Starting Autonomous Agent")
        p = subprocess.Popen([PY, str(AGENT_SCRIPT)], cwd=str(ROOT))
        p.wait()
        logging.warning("Autonomous Agent crashed. Restarting in 5 seconds...")
        time.sleep(5)

def trainer_runner():
    while True:
        logging.info("Starting Nightly Trainer")
        p = subprocess.Popen([PY, str(TRAINER_SCRIPT)], cwd=str(ROOT))
        p.wait()
        logging.warning("Nightly Trainer stopped. Restarting in 10 seconds...")
        time.sleep(10)

def feedback_collector_loop():
    while True:
        try:
            subprocess.run([PY, str(COLLECTOR_SCRIPT)], cwd=str(ROOT))
        except Exception as e:
            logging.error(f"Feedback collector error: {e}")
        time.sleep(60)  # collect every 60 seconds

if __name__ == "__main__":
    logging.info("=== STARTING FULL AI SYSTEM ===")

    # Run everything in background threads
    threading.Thread(target=streamlit_runner, daemon=True).start()
    threading.Thread(target=agent_runner, daemon=True).start()
    threading.Thread(target=trainer_runner, daemon=True).start()
    threading.Thread(target=feedback_collector_loop, daemon=True).start()

    print("🚀 AI SYSTEM STARTED")
    print("• Streamlit UI running")
    print("• Autonomous agent running")
    print("• Feedback collector running")
    print("• Nightly trainer running")
    print("Press CTRL+C to stop everything")

    # Keep main thread alive
    try:
        while True:
            time.sleep(5)
    except KeyboardInterrupt:
        logging.info("System stopped by user")
        print("\n🛑 System stopped.")
