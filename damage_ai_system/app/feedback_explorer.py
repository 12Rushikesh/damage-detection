import os
import sys

# Add project root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
from PIL import Image
from utils.safe_json import load_json_safe

MEMORY_FILE = "memory/feedback_buffer.json"
IMG_DIR = "data/feedback_images"

st.set_page_config(page_title="Feedback Explorer", layout="wide")
st.title("🖼️ Feedback Image Explorer")

feedback = load_json_safe(MEMORY_FILE, default=[])

if not feedback:
    st.info("No feedback images yet.")
    st.stop()

# Sidebar filters
st.sidebar.header("🔍 Filters")
min_iou = st.sidebar.slider("Min IoU Gain", 0.0, 1.0, 0.0)
max_conf = st.sidebar.slider("Max Model Confidence", 0.0, 1.0, 1.0)

filtered = [
    f for f in feedback
    if f.get("iou_gain", 0) >= min_iou
    and f.get("model_confidence", 1) <= max_conf
]

st.write(f"Showing {len(filtered)} / {len(feedback)} samples")

cols = st.columns(3)

for idx, item in enumerate(filtered):
    img_path = item.get("image_path")
    if not img_path or not os.path.exists(img_path):
        continue

    with cols[idx % 3]:
        st.image(Image.open(img_path), use_column_width=True)
        st.caption(
            f"ID: {item['image_id']}\n"
            f"IoU Gain: {item['iou_gain']}\n"
            f"Conf: {item['model_confidence']}"
        )
