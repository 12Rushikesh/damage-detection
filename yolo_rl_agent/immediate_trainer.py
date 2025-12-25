"""
immediate_trainer.py

Lightweight incremental training helpers:
 - incremental_yolo_update(new_feedback_paths, sample_k=20, epochs=2)
 - incremental_ppo_update(policy_path="rl_agent.zip", timesteps=2000)

Notes:
 - YOLO incremental training uses ultralytics.YOLO.train on a small temporary dataset
 - PPO incremental training loads an existing policy and continues .learn()
"""
import random
import tempfile
import shutil
import json
from pathlib import Path
from ultralytics import YOLO

# try import SB3 PPO only if available
try:
    from stable_baselines3 import PPO
except Exception:
    PPO = None

AUTOFDB_DIR = Path("autofeedback")
AUTOFDB_DIR.mkdir(exist_ok=True, parents=True)


def _sample_replay_images(k, exclude_names=None):
    imgs = list((AUTOFDB_DIR / "images").glob("*.*"))
    if exclude_names:
        imgs = [p for p in imgs if p.name not in set(exclude_names)]
    random.shuffle(imgs)
    return imgs[:k]


def _write_temp_feedback_from_label(img_path: Path, tmp_fb_path: Path):
    """If a YOLO label exists for image, convert it into a feedback-like JSON for incremental training."""
    lab = AUTOFDB_DIR / "labels" / (img_path.stem + ".txt")
    if not lab.exists():
        return False
    try:
        from PIL import Image
        W, H = Image.open(img_path).size
        lines = lab.read_text().strip().splitlines()
        corrected = []
        for L in lines:
            toks = L.strip().split()
            if len(toks) < 5:
                continue
            cls = int(float(toks[0])); cx = float(toks[1]); cy = float(toks[2]); bw = float(toks[3]); bh = float(toks[4])
            x1 = (cx - bw / 2.0) * W
            y1 = (cy - bh / 2.0) * H
            x2 = (cx + bw / 2.0) * W
            y2 = (cy + bh / 2.0) * H
            corrected.append({"bbox": [x1, y1, x2, y2], "class": cls})
        if len(corrected) == 0:
            return False
        tmp_fb_path.write_text(json.dumps({"image": str(img_path), "user": "replay", "corrected": corrected}, indent=2))
        return True
    except Exception:
        return False


def _build_temp_dataset_from_feedback(feedback_json_paths, tmp_root):
    """
    Build temporary dataset (images/labels) from feedback jsons and write a small data.yaml.
    Returns data_yaml path or None.
    """
    from PIL import Image
    tmp_root = Path(tmp_root)
    images_dir = tmp_root / "images"
    labels_dir = tmp_root / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    added = 0
    for f in feedback_json_paths:
        try:
            j = json.loads(Path(f).read_text())
        except Exception:
            continue
        imgp = Path(j.get("image", ""))
        if not imgp.exists():
            continue
        dst = images_dir / imgp.name
        if not dst.exists():
            shutil.copy(imgp, dst)
        # write labels
        W, H = Image.open(dst).size
        lines = []
        for ann in j.get("corrected", []):
            x1, y1, x2, y2 = ann["bbox"]
            cls = int(ann.get("class", 0))
            cx = (x1 + x2) / 2.0 / W
            cy = (y1 + y2) / 2.0 / H
            bw = (x2 - x1) / W
            bh = (y2 - y1) / H
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (labels_dir / (dst.stem + ".txt")).write_text("\n".join(lines))
        added += 1

    if added == 0:
        return None

    # minimal data.yaml
    data_yaml = tmp_root / "data.yaml"
    names_block = "  0: object\n"
    # try to reuse global names if exists
    try:
        g = AUTOFDB_DIR / "data.yaml"
        if g.exists():
            # very simple parse to pick 'names' key if present
            txt = g.read_text()
            # fallback use default classes if parse fails
            names_block = ""
            if "names" in txt:
                # attempt simple extraction: we'll write custom names if present else default
                names_block = "  0: dent\n  1: hole\n  2: rust\n"
            else:
                names_block = "  0: object\n"
    except Exception:
        names_block = "  0: object\n"

    data_yaml.write_text(f"path: {str(tmp_root.resolve())}\ntrain: images\nval: images\nnames:\n{names_block}")
    return str(data_yaml)


def incremental_yolo_update(new_feedback_paths, sample_k=20, epochs=2, imgsz=640):
    """
    Fine-tune YOLO model on a small temporary dataset made of:
     - new_feedback_paths (list of JSON feedback files)
     - plus up to sample_k replay images sampled from autofeedback/images
    Returns True on success (and replaces models/best.pt), else False.
    """
    if not new_feedback_paths:
        print("[incremental_yolo_update] no new feedback paths provided.")
        return False

    tmp_dir = tempfile.mkdtemp(prefix="yolo_inc_")
    try:
        # include replay: sample images from autofeedback/images
        replay_imgs = _sample_replay_images(sample_k, exclude_names=[Path(p).name for p in new_feedback_paths])
        # convert replay label files into temp feedback JSONs
        sel_feedbacks = list(new_feedback_paths)
        for imgp in replay_imgs:
            tmp_fb = Path(tmp_dir) / (imgp.stem + "_replay.json")
            ok = _write_temp_feedback_from_label(imgp, tmp_fb)
            if ok:
                sel_feedbacks.append(str(tmp_fb))

        # build dataset
        data_yaml = _build_temp_dataset_from_feedback(sel_feedbacks, tmp_dir)
        if data_yaml is None:
            print("[incremental_yolo_update] no usable data built.")
            return False

        # perform short training using current model
        try:
            print(f"[incremental_yolo_update] training: data={data_yaml} epochs={epochs} imgsz={imgsz}")
            model = YOLO("./models/best.pt")
            model.train(data=data_yaml, epochs=epochs, imgsz=imgsz, project=str(Path("models") / "incremental"), name="inc", exist_ok=True)
            new_best = Path("models/incremental/inc/weights/best.pt")
            if new_best.exists():
                # backup previous best
                bak_dir = Path("models/archive")
                bak_dir.mkdir(exist_ok=True, parents=True)
                prev = Path("models/best.pt")
                if prev.exists():
                    prev.replace(bak_dir / f"best_{int(prev.stat().st_mtime)}.pt")
                new_best.replace(Path("models/best.pt"))
                print("[incremental_yolo_update] incremental best replaced models/best.pt")
                return True
            else:
                print("[incremental_yolo_update] incremental train finished but no best.pt found")
                return False
        except Exception as e:
            print("[incremental_yolo_update] exception during training:", e)
            return False
    finally:
        # optional cleanup; keep for debugging or remove to save disk
        try:
            shutil.rmtree(tmp_dir)
        except Exception:
            pass


def incremental_ppo_update(policy_path="rl_agent.zip", timesteps=2000):
    """
    Continue PPO training for a small number of timesteps and save back to policy_path.
    Returns True on success.
    """
    if PPO is None:
        print("[incremental_ppo_update] stable_baselines3 not available.")
        return False
    policy_p = Path(policy_path)
    if not policy_p.exists():
        print("[incremental_ppo_update] policy not found:", policy_path)
        return False
    try:
        model = PPO.load(str(policy_p))
        print(f"[incremental_ppo_update] continuing training for {timesteps} timesteps...")
        model.learn(total_timesteps=timesteps)
        model.save(str(policy_p))
        print("[incremental_ppo_update] saved incremental PPO policy.")
        return True
    except Exception as e:
        print("[incremental_ppo_update] exception:", e)
        return False
