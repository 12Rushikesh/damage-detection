import os
import sys

# ==============================
# Add project root to PYTHONPATH
# ==============================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
from agent.brain import LearningAgent
from agent.intelligence import IntelligenceAgent
from utils.versioning import promote_or_rollback
import subprocess


st.set_page_config(page_title="AI Control Center", layout="wide")

st.title("🧠 Damage Detection AI – Control Center")

# =========================
# Load Agents
# =========================
learning_agent = LearningAgent()
intel_agent = IntelligenceAgent()

# =========================
# FEEDBACK SUMMARY
# =========================
st.header("📊 Feedback Memory Status")
summary = learning_agent.summary()

st.metric("Total Feedback Samples", summary["samples"])
st.metric("Avg IoU Gain", summary["avg_iou_gain"])
st.metric("Avg Model Confidence", summary["avg_confidence"])

# =========================
# RETRAIN DECISION
# =========================
st.header("🤖 Learning Agent Decision")
decision = learning_agent.think()

if decision["should_retrain"]:
    st.success(f"✅ Retraining Allowed: {decision['reason']}")
else:
    st.warning(f"⏳ Retraining Blocked: {decision['reason']}")

# =========================
# NEW DAMAGE DISCOVERY
# =========================
st.header("🧬 New Damage Discovery")
intel_report = intel_agent.analyze_world()

if intel_report["new_damage_detected"]:
    st.error("⚠️ New damage patterns detected")
    for c in intel_report["clusters"]:
        st.write(f"Cluster {c['cluster']} → Samples: {c['samples']}")
else:
    st.success("✅ No unknown damage patterns detected")

# =========================
# SAFE RETRAIN BUTTON
# =========================
st.header("🔁 Safe Model Update")

if decision["should_retrain"]:
    if st.button("🚀 Run Safe Fine-Tuning"):
        with st.spinner("Fine-tuning model safely..."):
            subprocess.run(["python", "training/fine_tune.py"])

        st.success("Training completed. Validating model...")

        # Find latest model
        models = sorted(os.listdir("models/production"))
        new_model = f"models/production/{models[-1]}"

        approved, msg = promote_or_rollback(new_model)
        if approved:
            st.success(f"✅ Model promoted: {msg}")
        else:
            st.error(f"❌ Model rejected: {msg}")
else:
    st.info("Retraining is disabled until conditions are met.")
