# qwen_client.py
# Simple client to call local Qwen-VL llama.cpp style server (http://127.0.0.1:8080)
# Expects the server to accept /v1/chat/completions POST returning choices[0].message.content
# The prompt asks the model to output JSON: list of { "class": "<name>", "bbox": [x1,y1,x2,y2] }
# The function returns a list of dicts or raises.

import requests
import base64
import json
from pathlib import Path
from typing import List, Dict

QWEN_URL = "http://127.0.0.1:8080/v1/chat/completions"
TIMEOUT = 60  # seconds

# adapt this prompt for better quality if needed
_PROMPT_TEMPLATE = """You are an expert visual annotator. Given the image and the current YOLO detections (if any),
output corrected detections in strict JSON format ONLY, as a list of objects with keys:
  - class: one of {classes}
  - bbox: [x1, y1, x2, y2] in pixel coordinates (top-left x,y and bottom-right x,y)

YOLO boxes: {yolo}
Image size: width={W}, height={H}

If nothing detected, return an empty list [].
Return valid JSON only, without extra text.
"""

def call_qwen_with_image(image_path: str, yolo_boxes: List[List[float]], classes: List[str]) -> List[Dict]:
    """
    image_path: path to image file
    yolo_boxes: list of [x1,y1,x2,y2] floats (could be empty)
    classes: list of class names
    returns: list of { "class": "<name>", "bbox": [x1,y1,x2,y2] }
    """
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(str(p))

    # read image and base64 encode
    b = p.read_bytes()
    img_b64 = base64.b64encode(b).decode()

    # format YOLO list as string for prompt
    yolo_repr = json.dumps(yolo_boxes)

    # Compose user content as mix of text + image (many llama-cpp servers support "image_url" with data URI)
    prompt = _PROMPT_TEMPLATE.format(classes=json.dumps(classes), yolo=yolo_repr, W=p.width if hasattr(p, "width") else "?", H=p.height if hasattr(p, "height") else "?")
    # Some servers accept the image as a separate block in "messages" content (we'll try both)
    body = {
        "model": "qwen-vl-3b",
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": f"data:image/jpeg;base64,{img_b64}"}
            ]}
        ],
        "max_tokens": 1024,
        "temperature": 0.0,
        "top_p": 0.95,
    }

    try:
        resp = requests.post(QWEN_URL, json=body, timeout=TIMEOUT)
        resp.raise_for_status()
        js = resp.json()
        # The model's reply structure may vary; try to extract the content robustly
        content = None
        # typical: choices[0].message.content
        if "choices" in js and len(js["choices"]) > 0:
            choice = js["choices"][0]
            if isinstance(choice.get("message"), dict) and "content" in choice["message"]:
                content = choice["message"]["content"]
            elif "text" in choice:
                content = choice["text"]
            elif "message" in choice and isinstance(choice["message"], str):
                content = choice["message"]
        if content is None:
            # fallback: whole json as string
            content = json.dumps(js)

        # content may be a dict/list already or a string containing JSON
        if isinstance(content, (list, dict)):
            parsed = content
        else:
            # try to extract JSON substring
            txt = content.strip()
            # sometimes model responds with ```json ... ```
            if "```" in txt:
                # extract between triple backticks
                parts = txt.split("```")
                # choose the chunk that looks like JSON
                for part in parts:
                    try:
                        parsed = json.loads(part.strip())
                        break
                    except Exception:
                        parsed = None
            else:
                try:
                    parsed = json.loads(txt)
                except Exception:
                    # try to find first '[' ... ']'
                    start = txt.find("[")
                    end = txt.rfind("]")
                    if start != -1 and end != -1:
                        try:
                            parsed = json.loads(txt[start:end+1])
                        except Exception:
                            parsed = []
                    else:
                        parsed = []

        # normalize parsed to list of dicts with class & bbox
        out = []
        if isinstance(parsed, list):
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                cls = item.get("class") or item.get("label") or item.get("class_name") or item.get("name")
                bbox = item.get("bbox") or item.get("box") or item.get("bbox_xyxy")
                if cls is None or bbox is None:
                    continue
                # if class is index, map to classes list if possible
                if isinstance(cls, int):
                    if 0 <= cls < len(classes):
                        cls_name = classes[cls]
                    else:
                        cls_name = str(cls)
                else:
                    cls_name = str(cls)
                # bbox ensure 4 numbers
                try:
                    bx = [int(float(x)) for x in bbox]
                    if len(bx) == 4:
                        out.append({"class": cls_name, "bbox": bx})
                except Exception:
                    continue
        return out
    except Exception as e:
        raise RuntimeError(f"Qwen request failed: {e}")
