from agent.brain import LearningAgent
from utils.versioning import promote_or_rollback
import subprocess
import os

def run_pipeline():
    agent = LearningAgent()
    decision = agent.think()

    print("🧠 Agent Decision:", decision)

    if not decision["should_retrain"]:
        print("⏳ Learning skipped")
        return

    print("🚀 Starting safe fine-tuning...")
    subprocess.run(["python", "training/fine_tune.py"])

    models = sorted(os.listdir("models/production"))
    new_model = f"models/production/{models[-1]}"

    approved, msg = promote_or_rollback(new_model)
    print("📊 Result:", msg)


if __name__ == "__main__":
    run_pipeline()
