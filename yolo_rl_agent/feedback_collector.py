"""
feedback_collector.py

Responsibilities:
- Collect feedback records from the UI/feedback folder or from feedback_manager if present.
- Normalize records into a simple JSON structure and append to feedback/queue.jsonl

Expected feedback record minimal schema (either already present or normalized here):
{
  "image_path": "incoming/img_001.jpg",
  "detected": [ {"cls": "person", "bbox": [x1,y1,x2,y2], "score": 0.82}, ... ],
  "feedback": [ {"type": "correct", "bbox_idx": 0}, {"type": "wrong", "bbox_idx": 2}, {"type": "missed", "cls": "helmet", "bbox": [x1,y1,x2,y2]} ],
  "timestamp": "2025-12-12T18:05:00Z",
  "user_id": "user123"
}

Notes:
- This file is intentionally tolerant: if you have a feedback_manager.py with different functions, adapt `try` blocks.
"""

import os
import json
import time
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FEEDBACK_DIR = ROOT / "feedback"
QUEUE_FILE = FEEDBACK_DIR / "queue.jsonl"
FEEDBACK_MANAGER_PY = ROOT / "feedback_manager.py"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def read_feedback_from_files():
    """Read any json/jsonl files from feedback/Incoming and normalize them."""
    records = []
    if not FEEDBACK_DIR.exists():
        FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    for p in FEEDBACK_DIR.glob("*.jsonl"):
        try:
            with p.open("r", encoding="utf8") as fh:
                for line in fh:
                    try:
                        records.append(json.loads(line.strip()))
                    except Exception as e:
                        logging.warning("Skipping bad line in %s: %s", p, e)
        except Exception as e:
            logging.warning("Could not read %s: %s", p, e)

    # also pick up single-file json entries
    for p in FEEDBACK_DIR.glob("*.json"):
        try:
            with p.open("r", encoding="utf8") as fh:
                data = json.load(fh)
                # either list or single record
                if isinstance(data, list):
                    records.extend(data)
                else:
                    records.append(data)
        except Exception as e:
            logging.warning("Could not parse %s: %s", p, e)

    return records


def read_feedback_from_manager():
    """If you have a feedback_manager with a 'pop_feedback' or 'list' API, try to use it."""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("feedback_manager", str(FEEDBACK_MANAGER_PY))
        if spec:
            fm = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fm)
            # try common functions
            if hasattr(fm, "pop_feedback"):
                recs = []
                while True:
                    item = fm.pop_feedback(block=False)
                    if not item:
                        break
                    recs.append(item)
                return recs
            if hasattr(fm, "list_pending"):
                return fm.list_pending()
    except Exception as e:
        logging.debug("No usable feedback_manager found or error calling it: %s", e)
    return []


def append_to_queue(records):
    if not records:
        return 0
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    with QUEUE_FILE.open("a", encoding="utf8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(records)


def collect_once():
    recs = []
    recs.extend(read_feedback_from_manager())
    recs.extend(read_feedback_from_files())
    added = append_to_queue(recs)
    logging.info("Collected %d feedback records", added)
    return added


if __name__ == "__main__":
    logging.info("Running feedback_collector (single run)")
    count = collect_once()
    print(f"Collected {count} records")
