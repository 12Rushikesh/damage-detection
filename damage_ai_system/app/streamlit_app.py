import os
import sys
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# --------------------------------------------------
# Project root fix
# --------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.feedback_store import append_feedback

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
MODEL_PATH = r"D:\Rushikesh\project\Dam\damage_ai_system\models\production\best.pt"
CLASSES = ["dent", "hole", "rust"]

model = YOLO(MODEL_PATH)

st.set_page_config(page_title="Container Damage AI", layout="wide")
st.title("🚢 Container Damage Inspection System")

# --------------------------------------------------
# Severity calculation
# --------------------------------------------------
def severity_from_box(box, img_w, img_h):
    x1, y1, x2, y2 = box
    area = (x2 - x1) * (y2 - y1)
    img_area = img_w * img_h
    ratio = area / img_area

    if ratio < 0.02:
        return "Minor"
    elif ratio < 0.06:
        return "Moderate"
    else:
        return "Major"

# --------------------------------------------------
# Sidebar input
# --------------------------------------------------
mode = st.sidebar.selectbox(
    "Select Input Type",
    ["Image", "Video", "RTSP / CCTV"]
)

# --------------------------------------------------
# IMAGE MODE
# --------------------------------------------------
if mode == "Image":
    uploaded = st.file_uploader("Upload Container Image", type=["jpg", "png"])

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        img_np = np.array(image)
        h, w = img_np.shape[:2]

        results = model(img_np)[0]

        st.subheader("🔍 Detection Results")
        drawn = img_np.copy()
        predicted_boxes = []
        confidences = []

        for box, cls, conf in zip(
            results.boxes.xyxy,
            results.boxes.cls,
            results.boxes.conf
        ):
            x1, y1, x2, y2 = map(int, box)
            predicted_boxes.append([x1, y1, x2, y2])
            confidences.append(float(conf))

            sev = severity_from_box([x1, y1, x2, y2], w, h)
            label = f"{CLASSES[int(cls)]} | {sev} | {conf:.2f}"

            cv2.rectangle(drawn, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(drawn, label, (x1, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

        st.image(drawn, use_column_width=True)

        # ---------------- Manual labeling fallback ----------------
        st.subheader("✍️ Manual Labeling (if AI misses damage)")

        manual = st.checkbox("Add manual damage box")

        user_boxes = []
        damage_type = "dent"

        if manual:
            col1, col2 = st.columns(2)
            with col1:
                x1 = st.number_input("x1", 0, w)
                y1 = st.number_input("y1", 0, h)
                x2 = st.number_input("x2", 0, w)
                y2 = st.number_input("y2", 0, h)
            with col2:
                damage_type = st.selectbox("Damage Type", CLASSES)

            user_boxes.append([x1, y1, x2, y2])

        if st.button("💾 Save Feedback"):
            append_feedback(
                image_pil=image,
                predicted_boxes=predicted_boxes,
                user_boxes=user_boxes if user_boxes else predicted_boxes,
                model_confidence=float(np.mean(confidences)) if confidences else 0.0,
                damage_type=damage_type
            )
            st.success("Feedback saved for learning")

# --------------------------------------------------
# VIDEO MODE
# --------------------------------------------------
elif mode == "Video":
    uploaded = st.file_uploader("Upload Video", type=["mp4", "avi"])
    if uploaded:
        tfile = open("temp.mp4", "wb")
        tfile.write(uploaded.read())
        cap = cv2.VideoCapture("temp.mp4")

        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame, conf=0.4)[0]
            for box, cls in zip(results.boxes.xyxy, results.boxes.cls):
                x1,y1,x2,y2 = map(int, box)
                cv2.rectangle(frame, (x1,y1),(x2,y2),(0,0,255),2)
                cv2.putText(frame, CLASSES[int(cls)], (x1,y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)

            stframe.image(frame, channels="BGR")

        cap.release()

# --------------------------------------------------
# RTSP MODE
# --------------------------------------------------
elif mode == "RTSP / CCTV":
    rtsp_url = st.text_input("Enter RTSP URL")

    if st.button("▶ Start Stream"):
        cap = cv2.VideoCapture(rtsp_url)
        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.error("RTSP stream not available")
                break

            results = model(frame, conf=0.4)[0]
            for box, cls in zip(results.boxes.xyxy, results.boxes.cls):
                x1,y1,x2,y2 = map(int, box)
                cv2.rectangle(frame, (x1,y1),(x2,y2),(255,0,0),2)
                cv2.putText(frame, CLASSES[int(cls)], (x1,y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,0,0),2)

            stframe.image(frame, channels="BGR")

        cap.release()
