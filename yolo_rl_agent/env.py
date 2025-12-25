# app_streamlit.py
# Streamlit annotator + embedded dashboard (fixed retrain & logs)
#
# Requirements:
# - streamlit, ultralytics (optional), pillow, numpy, opencv-python, requests
# - rl_inference.py, env.py, rl_train.py, qwen_client.py (optional) in same folder
#
# Run:
# streamlit run app_streamlit.py

import streamlit as st
from pathlib import Path
from PIL import Image
import numpy as np
import json
import base64
from io import BytesIO
import subprocess
import threading
import time
import os
import shutil
from datetime import datetime

# Optional imports (wrapped)
try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

try:
    from rl_inference import refine_boxes
    PPO_AVAILABLE = True
except Exception:
    refine_boxes = None
    PPO_AVAILABLE = False

try:
    from qwen_client import call_qwen_with_image
    QWEN_AVAILABLE = True
except Exception:
    call_qwen_with_image = None
    QWEN_AVAILABLE = False

# -------------------------
# Config & paths
# -------------------------
CLASSES = ["dent", "hole", "rust"]
NC = len(CLASSES)

MODELS_DIR = Path("models")
YOLO_WEIGHTS = MODELS_DIR / "best.pt"
PPO_POLICY = Path("rl_agent.zip")
RL_TRAIN_SCRIPT = Path("rl_train.py")

INCOMING = Path("incoming")
FEEDBACK = Path("feedback")
AUTOFEED = Path("autofeedback")
AUTO_IMG = AUTOFEED / "images"
AUTO_LABELS = AUTOFEED / "labels"
TEMP_TRAIN = AUTOFEED / "_temp_train"
LOG_DIR = Path("train_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

YOLO_LOG = LOG_DIR / "yolo_retrain.log"
PPO_LOG = LOG_DIR / "ppo_retrain.log"
APP_LOG = Path("hybrid_agent.log")

# ensure directories exist
for p in [INCOMING, FEEDBACK, AUTO_IMG, AUTO_LABELS, MODELS_DIR, TEMP_TRAIN]:
    p.mkdir(parents=True, exist_ok=True)

# -------------------------
# Helpers
# -------------------------
def pil_to_b64(img):
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def load_image(uploaded):
    pil = Image.open(uploaded).convert("RGB")
    return pil, np.array(pil)

def save_yolo_label(path, labels):
    with open(path, "w") as f:
        for line in labels:
            f.write(line + "\n")

def convert_ann_to_yolo_lines(anns, img_w, img_h):
    lines = []
    for a in anns:
        if a.get("type") == "rect":
            x1,y1,x2,y2 = a["bbox"]
            cls = int(a.get("class_id", a.get("class", 0)))
        elif a.get("type") == "poly":
            pts = a.get("points", [])
            xs = [p.get("x",0) for p in pts]; ys = [p.get("y",0) for p in pts]
            if not xs or not ys:
                continue
            x1,y1,x2,y2 = min(xs), min(ys), max(xs), max(ys)
            cls = int(a.get("class_id", a.get("class", 0)))
        else:
            continue
        cx = (x1 + x2) / 2.0 / img_w
        cy = (y1 + y2) / 2.0 / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines

def yolo_txt_to_ann_list(txt_lines, W, H):
    out = []
    for l in txt_lines:
        if not l.strip():
            continue
        toks = l.strip().split()
        if len(toks) < 5:
            continue
        cls = int(float(toks[0])); cx=float(toks[1]); cy=float(toks[2]); bw=float(toks[3]); bh=float(toks[4])
        x1 = int(max(0, (cx - bw/2.0) * W))
        y1 = int(max(0, (cy - bh/2.0) * H))
        x2 = int(min(W-1, (cx + bw/2.0) * W))
        y2 = int(min(H-1, (cy + bh/2.0) * H))
        out.append({"type":"rect", "bbox":[x1,y1,x2,y2], "class_id":cls, "class_name":CLASSES[cls] if cls < len(CLASSES) else str(cls)})
    return out

def tail_file(path: Path, n=200):
    if not path.exists():
        return ""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            block = 1024
            data = b""
            while size > 0 and len(data) < n * 200:
                size = max(0, size - block)
                f.seek(size)
                data = f.read() + data
                if len(data) > n * 200:
                    break
            text = data.decode(errors="ignore")
            lines = text.splitlines()[-n:]
            return "\n".join(lines)
    except Exception:
        return ""

def model_mtime(path: Path):
    if path.exists():
        return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    return "missing"

# -------------------------
# TEMP TRAIN PREP & VALIDATION
# -------------------------
def get_recent_autofeed_images(limit=50):
    imgs = sorted(list(AUTO_IMG.glob("*.*")), key=lambda p: p.stat().st_mtime, reverse=True)
    return imgs[:limit]

def prepare_temp_train_dir(limit=50):
    """Create TEMP_TRAIN with images/labels copied from autofeed (up to limit)."""
    if TEMP_TRAIN.exists():
        shutil.rmtree(TEMP_TRAIN)
    imgs = get_recent_autofeed_images(limit=limit)
    if not imgs:
        return None
    imgs_dir = TEMP_TRAIN / "images"
    labels_dir = TEMP_TRAIN / "labels"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    matched = 0
    for src in imgs:
        dst = imgs_dir / src.name
        shutil.copy2(src, dst)
        label_src = AUTO_LABELS / (src.stem + ".txt")
        if label_src.exists():
            shutil.copy2(label_src, labels_dir / (src.stem + ".txt"))
            matched += 1
        else:
            # create empty label
            (labels_dir / (src.stem + ".txt")).write_text("")
    # write data.yaml
    data_yaml = TEMP_TRAIN / "data.yaml"
    data_yaml.write_text(f"path: {str(TEMP_TRAIN.resolve())}\ntrain: images\nval: images\nnc: {NC}\nnames: {CLASSES}\n")
    return TEMP_TRAIN

def validate_autofeedback_dataset(root: Path, min_images=5):
    images_dir = root / "images"
    labels_dir = root / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        return False, "images/labels folders missing"
    images = sorted(list(images_dir.glob("*.*")))
    labels = sorted(list(labels_dir.glob("*.txt")))
    if len(images) < min_images:
        return False, f"Not enough images ({len(images)}). Need at least {min_images}."
    matched = 0
    for img in images:
        if (labels_dir / f"{img.stem}.txt").exists():
            matched += 1
    if matched < min_images:
        return False, f"Only {matched} images have matching labels (need {min_images})."
    return True, f"Dataset OK ({matched} labeled images)."

# -------------------------
# Subprocess runner (background) with logging
# -------------------------
def run_subprocess_in_thread(cmd, log_path: Path, running_flag_name: str, finish_message: str = None):
    """
    Spawn cmd (list) in background thread, stream stdout/stderr to log_path.
    Uses st.session_state[running_flag_name] to mark running state (True/False).
    """
    def _runner():
        st.session_state[running_flag_name] = True
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "wb") as logf:
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                # stream output
                while True:
                    out = proc.stdout.readline()
                    if out == b'' and proc.poll() is not None:
                        break
                    if out:
                        logf.write(out)
                        logf.flush()
                rc = proc.poll()
                if rc == 0:
                    msg = f"{finish_message or 'Process'} completed successfully at {datetime.now().isoformat()}.\n"
                else:
                    msg = f"{finish_message or 'Process'} exited with return code {rc} at {datetime.now().isoformat()}.\n"
                logf.write(msg.encode())
                logf.flush()
            except Exception as e:
                err = f"Subprocess runner exception: {e}\n"
                logf.write(err.encode())
                logf.flush()
            finally:
                st.session_state[running_flag_name] = False

    threading.Thread(target=_runner, daemon=True).start()

# -------------------------
# Agent process management (store in session_state)
# -------------------------
if "agent_proc" not in st.session_state:
    st.session_state.agent_proc = None
if "current_ann" not in st.session_state:
    st.session_state.current_ann = []
if "last_uploaded_name" not in st.session_state:
    st.session_state.last_uploaded_name = ""
if "yolo_retrain_running" not in st.session_state:
    st.session_state.yolo_retrain_running = False
if "ppo_retrain_running" not in st.session_state:
    st.session_state.ppo_retrain_running = False

# Try to load YOLO model once (for preview); failures are non-fatal.
yolo_model = None
if YOLO and YOLO_WEIGHTS.exists():
    try:
        yolo_model = YOLO(str(YOLO_WEIGHTS))
    except Exception:
        yolo_model = None

# -------------------------
# Streamlit UI: tabs
# -------------------------
st.set_page_config(layout="wide")
st.title("🧠 Hybrid Annotator — YOLO + QWEN-VL + PPO (LabelStudio-like Interface)")

tab_annot, tab_dash = st.tabs(["Annotator", "Dashboard"])

with tab_annot:
    st.subheader("Annotator — Human → Qwen → PPO/YOLO (manual controls)")
    uploaded = st.file_uploader("Upload an Image", type=["jpg","jpeg","png"])
    use_rl = st.checkbox("Enable PPO refinement (if available)", value=True)
    # YOLO auto-detect is forced
    auto_detect = True

    if uploaded:
        pil, arr = load_image(uploaded)
        h, w = arr.shape[:2]
        st.write(f"Image size: {w} x {h}")

        # Reset current_ann on new upload
        if st.session_state.last_uploaded_name != uploaded.name:
            st.session_state.current_ann = []
            st.session_state.last_uploaded_name = uploaded.name

        # Auto-run YOLO on upload
        if auto_detect:
            yolo_boxes = []
            if yolo_model:
                try:
                    res = yolo_model.predict(arr, conf=0.25)[0]
                    for b in res.boxes:
                        try:
                            coords = list(map(float, b.xyxy))
                            x1,y1,x2,y2 = coords[0],coords[1],coords[2],coords[3]
                        except Exception:
                            try:
                                x1,y1,x2,y2 = map(float, b.xyxy[0])
                            except Exception:
                                continue
                        yolo_boxes.append([x1,y1,x2,y2])
                    init_ann = [{"type":"rect", "bbox":list(map(int, b)), "class_id":0, "class_name":CLASSES[0]} for b in yolo_boxes]
                    if init_ann:
                        st.session_state.current_ann = init_ann
                        st.info("YOLO auto-detection completed.")
                    else:
                        st.info("YOLO ran but returned no boxes.")
                except Exception as e:
                    st.warning(f"YOLO auto inference error: {e}")
            else:
                st.error("YOLO model not available for auto detection.")

        # Buttons for each task (4 columns)
        col_buttons = st.columns(4)
        with col_buttons[0]:
            if st.button("Load Existing Labels"):
                human_label_path = AUTO_LABELS / (Path(uploaded.name).stem + ".txt")
                init_ann = []
                if human_label_path.exists():
                    try:
                        lines = human_label_path.read_text().strip().splitlines()
                        init_ann = yolo_txt_to_ann_list(lines, w, h)
                        st.success("Loaded existing human labels (priority).")
                    except Exception:
                        init_ann = []
                st.session_state.current_ann = init_ann

        with col_buttons[1]:
            if st.button("Run PPO Refinement"):
                if use_rl and PPO_AVAILABLE and PPO_POLICY.exists():
                    current_boxes = [a["bbox"] for a in st.session_state.current_ann if a.get("type") == "rect"]
                    try:
                        tmp = Path("temp_streamlit.jpg")
                        pil.save(tmp)
                        refined = refine_boxes(image_path=str(tmp), boxes=current_boxes, policy_path=str(PPO_POLICY), steps=5)
                        tmp.unlink(missing_ok=True)
                        init_ann = [{"type":"rect", "bbox":list(map(int, b)), "class_id":0, "class_name":CLASSES[0]} for b in refined]
                        st.session_state.current_ann = init_ann
                        st.success("PPO refinement applied.")
                    except Exception as e:
                        st.warning(f"PPO refine failed: {e}")
                else:
                    st.error("PPO not available or disabled.")

        with col_buttons[2]:
            if st.button("Run Qwen Supervision"):
                if QWEN_AVAILABLE:
                    current_boxes = [a["bbox"] for a in st.session_state.current_ann if a.get("type") == "rect"]
                    try:
                        tmpq = Path("temp_streamlit_qwen.jpg")
                        pil.save(tmpq)
                        qwen_out = call_qwen_with_image(str(tmpq), current_boxes, CLASSES)
                        tmpq.unlink(missing_ok=True)
                        q_ann = []
                        for it in qwen_out:
                            bbox = it.get("bbox")
                            cls_name = it.get("class")
                            if bbox and len(bbox) == 4:
                                class_id = CLASSES.index(cls_name) if cls_name in CLASSES else 0
                                q_ann.append({"type":"rect", "bbox":[int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])], "class_id":class_id, "class_name":cls_name})
                        if q_ann:
                            st.session_state.current_ann = q_ann
                            st.success("Qwen corrections applied.")
                        else:
                            st.info("Qwen returned no boxes — keeping current.")
                    except Exception as e:
                        st.warning(f"Qwen supervision failed: {e}")
                else:
                    st.error("Qwen not available.")

        with col_buttons[3]:
            if st.button("Auto Pipeline (YOLO -> PPO -> Qwen)"):
                # Run full automatic pipeline
                yolo_boxes = []
                if yolo_model:
                    try:
                        res = yolo_model.predict(arr, conf=0.25)[0]
                        for b in res.boxes:
                            try:
                                coords = list(map(float, b.xyxy))
                                x1,y1,x2,y2 = coords[0],coords[1],coords[2],coords[3]
                            except Exception:
                                try:
                                    x1,y1,x2,y2 = map(float, b.xyxy[0])
                                except Exception:
                                    continue
                            yolo_boxes.append([x1,y1,x2,y2])
                    except Exception as e:
                        st.warning(f"YOLO inference error: {e}")

                refined = yolo_boxes
                if use_rl and PPO_AVAILABLE and PPO_POLICY.exists():
                    try:
                        tmp = Path("temp_streamlit.jpg")
                        pil.save(tmp)
                        refined = refine_boxes(image_path=str(tmp), boxes=yolo_boxes, policy_path=str(PPO_POLICY), steps=5)
                        tmp.unlink(missing_ok=True)
                        st.info("PPO refinement applied.")
                    except Exception as e:
                        st.warning(f"PPO refine failed: {e}")

                if QWEN_AVAILABLE:
                    try:
                        tmpq = Path("temp_streamlit_qwen.jpg")
                        pil.save(tmpq)
                        qwen_out = call_qwen_with_image(str(tmpq), refined, CLASSES)
                        tmpq.unlink(missing_ok=True)
                        q_ann = []
                        for it in qwen_out:
                            bbox = it.get("bbox")
                            cls_name = it.get("class")
                            if bbox and len(bbox) == 4:
                                class_id = CLASSES.index(cls_name) if cls_name in CLASSES else 0
                                q_ann.append({"type":"rect", "bbox":[int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])], "class_id":class_id, "class_name":cls_name})
                        if q_ann:
                            st.session_state.current_ann = q_ann
                            st.success("Full pipeline completed with Qwen corrections.")
                        else:
                            init_ann = [{"type":"rect", "bbox":list(map(int, b)), "class_id":0, "class_name":CLASSES[0]} for b in refined]
                            st.session_state.current_ann = init_ann
                            st.info("Qwen returned no boxes — using YOLO/PPO results.")
                    except Exception as e:
                        st.warning(f"Qwen supervision failed: {e}")
                        init_ann = [{"type":"rect", "bbox":list(map(int, b)), "class_id":0, "class_name":CLASSES[0]} for b in refined]
                        st.session_state.current_ann = init_ann
                else:
                    init_ann = [{"type":"rect", "bbox":list(map(int, b)), "class_id":0, "class_name":CLASSES[0]} for b in refined]
                    st.session_state.current_ann = init_ann
                    st.info("Full pipeline completed without Qwen.")

        # Prepare canvas JSON and render (preserve canvas editor)
        img_b64 = pil_to_b64(pil)
        init_json = json.dumps(st.session_state.current_ann)

        editor_html = r"""
        <style>
        #wrap {position: relative; display: inline-block; border: 1px solid #444;}
        #bg {position:absolute; left:0; top:0;}
        canvas {position:absolute; left:0; top:0; z-index:2;}
        .toolbar button, .toolbar select {margin-right:10px;}
        .selected {stroke: blue; fill: rgba(0,0,255,0.1);}
        .resize-handle {fill: white; stroke: black; stroke-width:1; cursor: pointer;}
        </style>

        <div class="toolbar">
            <button onclick="setMode('rect')">Rectangle</button>
            <button onclick="setMode('poly')">Polygon</button>
            <button onclick="setMode('select')">Select/Edit</button>
            <button onclick="undo()">Undo</button>
            <button onclick="clearAll()">Clear</button>

            <select id="cls_select"></select>

            <button onclick="copyJSON()">Copy JSON</button>
            <button onclick="deleteSelected()">Delete Selected</button>
        </div>

        <div id="wrap">
            <img id="bg">
            <canvas id="layer"></canvas>
        </div>

        <script>
        let IMG_B64 = "IMG_B64_REPLACE";
        let W = IMG_W_REPLACE;
        let H = IMG_H_REPLACE;
        let INIT = INIT_REPLACE;
        let CLASS_LIST = CLASSLIST_REPLACE;

        let bg = document.getElementById("bg");
        bg.src = "data:image/png;base64," + IMG_B64;
        bg.width = W; bg.height = H;

        let canvas = document.getElementById("layer");
        canvas.width = W; canvas.height = H;
        let ctx = canvas.getContext("2d");

        let clsSel = document.getElementById("cls_select");
        CLASS_LIST.forEach((c,i)=>{
            let o=document.createElement("option");
            o.value=i;
            o.text=c;
            clsSel.appendChild(o);
        });

        let annotations = INIT || [];
        let mode = "select";
        let down=false, sx=0, sy=0;
        let poly=[];
        let selectedIndex = -1;
        let dragType = "";
        let dragOffsetX = 0, dragOffsetY = 0;

        function setMode(m) { mode = m; selectedIndex = -1; drawAll(); }

        function drawAll(){
            ctx.clearRect(0,0,W,H);
            annotations.forEach((a,i)=>{
                ctx.strokeStyle = (i === selectedIndex) ? "blue" : "red";
                ctx.lineWidth=2;
                if(a.type==="rect"){
                    let [x1,y1,x2,y2] = a.bbox;
                    ctx.strokeRect(x1,y1,x2-x1,y2-y1);
                    if (i === selectedIndex) {
                        drawResizeHandles(x1,y1,x2,y2);
                    }
                }
                if(a.type==="poly"){
                    if(a.points && a.points.length>0){
                        ctx.beginPath();
                        ctx.moveTo(a.points[0].x, a.points[0].y);
                        a.points.forEach(p=>ctx.lineTo(p.x,p.y));
                        ctx.closePath();
                        ctx.strokeStyle = (i === selectedIndex) ? "blue" : "orange";
                        ctx.stroke();
                    }
                }
                let labelX = a.type === "rect" ? a.bbox[0] : a.points[0].x;
                let labelY = a.type === "rect" ? a.bbox[1] - 5 : a.points[0].y - 5;
                ctx.fillStyle = "white";
                ctx.font = "12px Arial";
                ctx.fillText(a.class_name, labelX, labelY);
            });
            if(poly.length>0 && mode === "poly"){
                ctx.beginPath();
                ctx.moveTo(poly[0].x, poly[0].y);
                poly.forEach(p=>ctx.lineTo(p.x,p.y));
                ctx.strokeStyle="yellow"; ctx.stroke();
            }
        }

        function drawResizeHandles(x1,y1,x2,y2) {
            const handleSize = 8;
            ctx.fillRect(x1 - handleSize/2, y1 - handleSize/2, handleSize, handleSize);
            ctx.fillRect(x2 - handleSize/2, y1 - handleSize/2, handleSize, handleSize);
            ctx.fillRect(x1 - handleSize/2, y2 - handleSize/2, handleSize, handleSize);
            ctx.fillRect(x2 - handleSize/2, y2 - handleSize/2, handleSize, handleSize);
        }

        function getHandleUnderCursor(x, y, ann) {
            if (ann.type !== "rect") return "";
            const [x1,y1,x2,y2] = ann.bbox;
            const handleSize = 8;
            if (Math.abs(x - x1) < handleSize && Math.abs(y - y1) < handleSize) return "tl";
            if (Math.abs(x - x2) < handleSize && Math.abs(y - y1) < handleSize) return "tr";
            if (Math.abs(x - x1) < handleSize && Math.abs(y - y2) < handleSize) return "bl";
            if (Math.abs(x - x2) < handleSize && Math.abs(y - y2) < handleSize) return "br";
            return "";
        }

        function isPointInRect(px, py, x1, y1, x2, y2) {
            return px >= x1 && px <= x2 && py >= y1 && py <= y2;
        }

        function isPointInPoly(px, py, points) {
            let inside = false;
            for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
                let xi = points[i].x, yi = points[i].y;
                let xj = points[j].x, yj = points[j].y;
                let intersect = ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi);
                if (intersect) inside = !inside;
            }
            return inside;
        }

        canvas.onmousedown = e=>{
            let x = e.offsetX, y = e.offsetY;
            down = true;
            sx = x; sy = y;

            if (mode === "select") {
                selectedIndex = -1;
                for (let i = annotations.length - 1; i >= 0; i--) {
                    let a = annotations[i];
                    if (a.type === "rect") {
                        let handle = getHandleUnderCursor(x, y, a);
                        if (handle) {
                            selectedIndex = i;
                            dragType = "resize-" + handle;
                            drawAll();
                            return;
                        } else if (isPointInRect(x, y, ...a.bbox)) {
                            selectedIndex = i;
                            dragType = "move";
                            dragOffsetX = x - a.bbox[0];
                            dragOffsetY = y - a.bbox[1];
                            drawAll();
                            return;
                        }
                    } else if (a.type === "poly" && isPointInPoly(x, y, a.points)) {
                        selectedIndex = i;
                        dragType = "move";
                        dragOffsetX = x; dragOffsetY = y;
                        drawAll();
                        return;
                    }
                }
            } else if (mode === "rect") {
            } else if (mode === "poly") {
                poly.push({x: x, y: y});
                drawAll();
            }
        };

        canvas.onmousemove = e=>{
            let x = e.offsetX, y = e.offsetY;
            if (!down) return;

            if (mode === "select" && selectedIndex !== -1) {
                let a = annotations[selectedIndex];
                if (dragType === "move") {
                    if (a.type === "rect") {
                        let dx = x - dragOffsetX;
                        let dy = y - dragOffsetY;
                        let width = a.bbox[2] - a.bbox[0];
                        let height = a.bbox[3] - a.bbox[1];
                        a.bbox = [dx, dy, dx + width, dy + height];
                    } else if (a.type === "poly") {
                        let dx = x - sx;
                        let dy = y - sy;
                        a.points.forEach(p => { p.x += dx; p.y += dy; });
                        sx = x; sy = y;
                    }
                } else if (dragType.startsWith("resize-") && a.type === "rect") {
                    let [x1,y1,x2,y2] = a.bbox;
                    switch (dragType.slice(7)) {
                        case "tl": x1 = x; y1 = y; break;
                        case "tr": x2 = x; y1 = y; break;
                        case "bl": x1 = x; y2 = y; break;
                        case "br": x2 = x; y2 = y; break;
                    }
                    a.bbox = [Math.min(x1,x2), Math.min(y1,y2), Math.max(x1,x2), Math.max(y1,y2)];
                }
                drawAll();
                return;
            }

            if (mode === "rect") {
                drawAll();
                ctx.strokeStyle="yellow";
                ctx.strokeRect(sx, sy, x - sx, y - sy);
            }
        };

        canvas.onmouseup = e=>{
            let x = e.offsetX, y = e.offsetY;
            if (mode === "rect" && down) {
                let x1 = Math.min(sx, x), y1 = Math.min(sy, y);
                let x2 = Math.max(sx, x), y2 = Math.max(sy, y);
                if (x2 - x1 > 5 && y2 - y1 > 5) {
                    let cls = parseInt(clsSel.value);
                    annotations.push({
                        type: "rect",
                        bbox: [x1, y1, x2, y2],
                        class_id: cls,
                        class_name: CLASS_LIST[cls]
                    });
                }
                drawAll();
            }
            down = false;
            dragType = "";
        };

        canvas.ondblclick = e=>{
            if (mode === "poly" && poly.length >= 3) {
                let cls = parseInt(clsSel.value);
                annotations.push({
                    type: "poly",
                    points: [...poly],
                    class_id: cls,
                    class_name: CLASS_LIST[cls]
                });
                poly = [];
                drawAll();
            }
        };

        clsSel.onchange = () => {
            if (selectedIndex !== -1) {
                let cls = parseInt(clsSel.value);
                let a = annotations[selectedIndex];
                a.class_id = cls;
                a.class_name = CLASS_LIST[cls];
                drawAll();
            }
        };

        function deleteSelected() {
            if (selectedIndex !== -1) {
                annotations.splice(selectedIndex, 1);
                selectedIndex = -1;
                drawAll();
            }
        }

        function undo(){ annotations.pop(); drawAll(); }
        function clearAll(){ annotations=[]; poly=[]; drawAll(); }
        function copyJSON(){
            navigator.clipboard.writeText(JSON.stringify(annotations,null,2));
            alert("Copied JSON! Paste into right panel.");
        }

        drawAll();
        </script>
        """

        editor_html = (
            editor_html
            .replace("IMG_B64_REPLACE", img_b64)
            .replace("IMG_W_REPLACE", str(w))
            .replace("IMG_H_REPLACE", str(h))
            .replace("INIT_REPLACE", init_json)
            .replace("CLASSLIST_REPLACE", json.dumps(CLASSES))
        )

        col1, col2 = st.columns([2,1])
        with col1:
            st.subheader("✏️ Annotate Image (Enhanced Canvas - LabelStudio Style)")
            st.components.v1.html(editor_html, height=h + 300)

        with col2:
            st.subheader("📤 Annotations JSON & Actions (LabelStudio-like Panel)")
            ann_json = st.text_area("Annotations JSON (paste from Copy JSON to edit/save)", height=450)

            if st.button("💾 Save Feedback (from JSON)"):
                try:
                    data = json.loads(ann_json)
                    st.session_state.current_ann = data
                except Exception:
                    st.error("Invalid JSON — paste the JSON produced by Copy JSON.")
                    st.stop()

                corrected = []
                yolo_lines = []
                for a in data:
                    if a.get("type") == "rect":
                        x1,y1,x2,y2 = a["bbox"]
                        cls = int(a.get("class_id", a.get("class", 0)))
                    elif a.get("type") == "poly":
                        pts = a.get("points", [])
                        if not pts:
                            continue
                        xs = [p["x"] for p in pts]; ys = [p["y"] for p in pts]
                        x1,y1,x2,y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
                        cls = int(a.get("class_id", a.get("class", 0)))
                    else:
                        continue
                    corrected.append({"bbox":[int(x1),int(y1),int(x2),int(y2)], "class":cls})
                    cx = (x1 + x2)/2 / w; cy = (y1 + y2)/2 / h; bw = (x2 - x1) / w; bh=(y2 - y1)/h
                    yolo_lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

                # save image + autofeedback label
                img_path = INCOMING / uploaded.name
                pil.save(img_path)
                af_img = AUTO_IMG / uploaded.name
                af_label = AUTO_LABELS / (Path(uploaded.name).stem + ".txt")
                pil.save(af_img)
                save_yolo_label(af_label, yolo_lines)

                # also save feedback json for PPO pipeline
                ts = int(time.time()*1000)
                fb = FEEDBACK / f"feedback_{ts}.json"
                fb.write_text(json.dumps({"image":str(af_img.resolve()), "user":"streamlit", "corrected": corrected}, indent=2))

                # update data.yaml
                data_yaml = AUTOFEED / "data.yaml"
                data_yaml.write_text(f"path: {str(AUTOFEED.resolve())}\ntrain: images\nval: images\nnc: {NC}\nnames: {CLASSES}\n")
                st.success("Saved feedback → autofeedback + feedback JSON.")
                st.json(corrected)

            if st.button("✅ Accept Current as Correct (Auto-Save)"):
                boxes_to_save = []
                for a in st.session_state.current_ann:
                    if a.get("type") == "rect":
                        boxes_to_save.append(a["bbox"])
                    elif a.get("type") == "poly":
                        pts = a.get("points",[])
                        xs = [p["x"] for p in pts]; ys = [p["y"] for p in pts]
                        boxes_to_save.append([int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))])
                if not boxes_to_save:
                    st.error("No boxes to save.")
                else:
                    af_img = AUTO_IMG / uploaded.name
                    pil.save(af_img)
                    lines = []
                    for b in boxes_to_save:
                        x1,y1,x2,y2 = b
                        cx = (x1+x2)/2 / w; cy = (y1+y2)/2 / h; bw = (x2-x1)/w; bh=(y2-y1)/h
                        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                    af_label = AUTO_LABELS / (Path(uploaded.name).stem + ".txt")
                    save_yolo_label(af_label, lines)
                    st.success("Accepted and saved to autofeedback.")
                    ts = int(time.time()*1000)
                    fb = FEEDBACK / f"feedback_{ts}.json"
                    corrected_payload = [{"bbox":[float(x) for x in b], "class":0} for b in boxes_to_save]
                    fb.write_text(json.dumps({"image":str(af_img.resolve()), "user":"streamlit_user", "corrected": corrected_payload}, indent=2))
                    st.info(f"Saved feedback json {fb.name}")

with tab_dash:
    st.subheader("Agent Dashboard — Status & Controls")
    col_a, col_b = st.columns(2)
    with col_a:
        st.write("**Agent Process**")
        # agent process controls left as before (if you use external script)
        running = False
        st.write("Running:" , running)
        st.write("---")
        st.write("**Counts**")
        st.write("Incoming:", len(list(INCOMING.glob("*"))))
        st.write("Feedback JSONs:", len(list(FEEDBACK.glob("*.json"))))
        st.write("Autofeedback labels:", len(list(AUTO_LABELS.glob("*.txt"))))
        st.write("Autofeed images (recent up to 50):", len(get_recent_autofeed_images(limit=50)))
        st.write("---")
        st.write("**Models**")
        st.write("YOLO model:", "present" if YOLO_WEIGHTS.exists() else "missing")
        st.write("YOLO last modified:", model_mtime(YOLO_WEIGHTS))
        st.write("PPO policy:", "present" if PPO_POLICY.exists() else "missing")
        st.write("PPO last modified:", model_mtime(PPO_POLICY))

    with col_b:
        st.write("**Manual Controls (Buttons for Tasks)**")

        # ---------------- YOLO Update (uses up to 50 images) ----------------
        if st.button("Update YOLO Model (use latest up to 50 images)"):
            if st.session_state.yolo_retrain_running:
                st.info("YOLO retrain already running.")
            else:
                temp = prepare_temp_train_dir(limit=50)
                if temp is None:
                    st.error("No autofeed images available to train.")
                else:
                    ok, msg = validate_autofeedback_dataset(temp, min_images=5)
                    if not ok:
                        st.error(f"YOLO retrain blocked: {msg}")
                    else:
                        st.success(f"YOLO retrain starting: {msg}")
                        # Build ultralytics python -c command (runs training)
                        data_yaml = temp / "data.yaml"
                        epochs = 30  # default for daily small retrain; adjust as needed
                        # Build command robustly: use a short python script string
                        py_cmd = (
                            "from ultralytics import YOLO\n"
                            f"m=YOLO('{str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else 'yolov8n.pt'}')\n"
                            f"m.train(data=r'{str(data_yaml)}', epochs={epochs}, imgsz=640, batch=8, project='models/retrained', name='daily_autotrain')\n"
                        )
                        cmd = ["python", "-c", py_cmd]
                        run_subprocess_in_thread(cmd, YOLO_LOG, "yolo_retrain_running", finish_message="YOLO retrain")

        # ---------------- PPO Update (uses up to 50 images) ----------------
        if st.button("Update PPO Policy (use latest up to 50 images)"):
            if st.session_state.ppo_retrain_running:
                st.info("PPO retrain already running.")
            else:
                temp = prepare_temp_train_dir(limit=50)
                if temp is None:
                    st.error("No autofeed images available to train PPO.")
                else:
                    ok, msg = validate_autofeedback_dataset(temp, min_images=5)
                    if not ok:
                        st.error(f"PPO retrain blocked: {msg}")
                    else:
                        if not RL_TRAIN_SCRIPT.exists():
                            st.error("rl_train.py not found — cannot retrain PPO locally.")
                        else:
                            st.success(f"PPO retrain starting: {msg}")
                            # heuristic timesteps
                            n = len(list((temp / 'images').glob('*')))
                            base_timesteps = 200000
                            timesteps = int(base_timesteps * max(0.5, n / 50.0))
                            cmd = ["python", str(RL_TRAIN_SCRIPT), "--data", str(temp), "--timesteps", str(timesteps), "--save", str(PPO_POLICY)]
                            run_subprocess_in_thread(cmd, PPO_LOG, "ppo_retrain_running", finish_message="PPO retrain")

        # ---------------- Force YOLO full retrain (explicit) ----------------
        if st.button("Force YOLO Retrain (full)"):
            if st.session_state.yolo_retrain_running:
                st.info("YOLO retrain already running.")
            else:
                # Validate main AUTOFEED dataset (not temp)
                ok, msg = validate_autofeedback_dataset(AUTOFEED, min_images=10)
                if not ok:
                    st.error(f"YOLO retrain blocked: {msg}")
                else:
                    st.success("Starting full YOLO retrain (background).")
                    data_yaml = AUTOFEED / "data.yaml"
                    epochs = 50
                    py_cmd = (
                        "from ultralytics import YOLO\n"
                        f"m=YOLO('{str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else 'yolov8n.pt'}')\n"
                        f"m.train(data=r'{str(data_yaml)}', epochs={epochs}, imgsz=640, batch=8, project='models/retrained', name='autotrain')\n"
                    )
                    cmd = ["python", "-c", py_cmd]
                    run_subprocess_in_thread(cmd, YOLO_LOG, "yolo_retrain_running", finish_message="YOLO full retrain")

        # ---------------- Force PPO retrain (explicit) ----------------
        if st.button("Force PPO Retrain (full)"):
            if st.session_state.ppo_retrain_running:
                st.info("PPO retrain already running.")
            else:
                ok, msg = validate_autofeedback_dataset(AUTOFEED, min_images=10)
                if not ok:
                    st.error(f"PPO retrain blocked: {msg}")
                else:
                    if not RL_TRAIN_SCRIPT.exists():
                        st.error("rl_train.py not found — cannot retrain PPO locally.")
                    else:
                        st.success("Starting full PPO retrain (background).")
                        # default timesteps for full retrain
                        cmd = ["python", str(RL_TRAIN_SCRIPT), "--data", str(AUTOFEED), "--timesteps", "200000", "--save", str(PPO_POLICY)]
                        run_subprocess_in_thread(cmd, PPO_LOG, "ppo_retrain_running", finish_message="PPO full retrain")

        st.write("---")
        st.write("**Training Logs (YOLO / PPO tail)**")
        col_logs = st.columns(2)
        with col_logs[0]:
            st.write("YOLO log (tail)")
            st.code(tail_file(YOLO_LOG, n=200) or "No YOLO logs yet.", language="")
        with col_logs[1]:
            st.write("PPO log (tail)")
            st.code(tail_file(PPO_LOG, n=200) or "No PPO logs yet.", language="")

        st.write("---")
        st.write("**App Log (tail)**")
        st.code(tail_file(APP_LOG, n=200) or "No app logs yet.", language="")

    st.write("---")
    st.write("**Notes**")
    st.markdown("""
    - The retrain buttons will **validate the dataset** before starting. At least 5 labeled images are required for small retrains (adjustable).
    - YOLO retrains call `ultralytics.YOLO.train(...)` inside a background Python subprocess and write logs to `train_logs/yolo_retrain.log`.
    - PPO retrains call your local `rl_train.py` and write logs to `train_logs/ppo_retrain.log`.
    - Use the Dashboard logs panel to watch progress/errors. If a job exits quickly, check the corresponding log file to see why.
    - For automated daily retrain, use system cron/task-scheduler to call the same `python -c ...` or `rl_train.py` commands pointing at `autofeedback/_temp_train`.
    """)

# END OF FILE
