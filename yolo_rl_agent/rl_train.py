# rl_train.py
"""
Robust PPO trainer for box-refinement agent.

Features:
 - Auto-detects RefineEnv (env.py) and uses it. Falls back to DummyEnv.
 - CPU by default (device override available).
 - CheckpointCallback saves intermediate checkpoints.
 - Auto-resume from latest checkpoint if present.
 - CLI options for data path, timesteps, seed, checkpointing, device, tensorboard log.
"""

import argparse
import os
import re
from pathlib import Path
import time
import warnings
import numpy as np

# stable-baselines3 imports
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.utils import set_random_seed

# gym/gymnasium compatibility
try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:
    import gym
    from gym import spaces

# Try to import the real RefineEnv (from env.py created earlier).
# If not present, we'll use a DummyEnv so the script still runs.
try:
    from env import RefineEnv
    HAS_REFINE_ENV = True
except Exception:
    HAS_REFINE_ENV = False

# -------------------------
# Helpers
# -------------------------
EXPECTED_CKPT_RE = re.compile(r"ppo_step_(\d+)\.zip")

def find_latest_checkpoint(ckpt_dir: Path):
    """
    Find latest checkpoint matching pattern 'ppo_step_<steps>.zip'.
    Returns (Path or None, steps_int)
    """
    if not ckpt_dir.exists():
        return None, 0
    files = sorted([p for p in ckpt_dir.glob("ppo_step_*.zip")])
    if not files:
        return None, 0
    latest = files[-1]
    m = EXPECTED_CKPT_RE.search(latest.name)
    if m:
        steps = int(m.group(1))
    else:
        steps = 0
    return latest, steps

# Minimal DummyEnv if no RefineEnv available
class DummyEnv(gym.Env):
    def __init__(self, obs_dim=3076, action_dim=4, max_steps=10):
        super().__init__()
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(action_dim,), dtype=np.float32)
        self._step = 0
        self.max_steps = max_steps

    def reset(self, *, seed=None, options=None):
        self._step = 0
        # return obs, info
        return self.observation_space.sample(), {}

    def step(self, action):
        self._step += 1
        obs = self.observation_space.sample()
        reward = 0.0
        done = self._step >= self.max_steps
        return obs, reward, done, False, {}

def make_vec_env(data_root: str, max_steps_per_episode: int, seed: int):
    """
    Build a vectorized environment.
    If RefineEnv exists (env.py), instantiate it with the data_root.
    Otherwise use DummyEnv.
    """
    def _init_real():
        if HAS_REFINE_ENV:
            # RefineEnv expects data dir path (images/labels). Provide data_root.
            # RefineEnv signature: RefineEnv(data_dir: str, max_steps: int, crop_size=(55,55))
            return RefineEnv(str(data_root), max_steps=max_steps_per_episode)
        else:
            return DummyEnv(obs_dim=3076, action_dim=4, max_steps=max_steps_per_episode)

    return DummyVecEnv([_init_real])

# -------------------------
# Main training function
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Train PPO for box refinement.")
    parser.add_argument("--data", default="autofeedback/_temp_train", help="Path to training data folder (images/labels).")
    parser.add_argument("--timesteps", type=int, default=200000, help="Total timesteps to train (including checkpoints).")
    parser.add_argument("--save", default="models/rl_agent.zip", help="Final policy save path.")
    parser.add_argument("--checkpoint-dir", default="checkpoints", help="Directory to save checkpoints.")
    parser.add_argument("--checkpoint-freq", type=int, default=10000, help="Checkpoint frequency (timesteps).")
    parser.add_argument("--policy", default="MlpPolicy", help="SB3 policy name (MlpPolicy).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--device", default="cpu", help="Device for training (cpu or cuda). Default: cpu")
    parser.add_argument("--max-steps-per-episode", type=int, default=5, help="Max steps per episode for env.")
    parser.add_argument("--tensorboard-log", default="runs/ppo", help="TensorBoard log directory.")
    parser.add_argument("--policy-net-arch", type=str, default="256,128", help="Comma-separated net sizes for policy/vf (e.g. '256,128').")
    args = parser.parse_args()

    # ensure directories
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # set seed
    set_random_seed(args.seed)

    # Build env
    print(f"[train] data dir: {args.data}")
    env = make_vec_env(args.data, max_steps_per_episode=args.max_steps_per_episode, seed=args.seed)

    # Find latest checkpoint
    latest_ckpt, ckpt_steps = find_latest_checkpoint(ckpt_dir)
    if latest_ckpt is not None:
        print(f"[train] Found checkpoint: {latest_ckpt} (steps={ckpt_steps}) — will attempt resume.")
    else:
        print("[train] No checkpoint found — starting fresh training.")

    # parse policy net arch
    try:
        arch_list = [int(x) for x in args.policy_net_arch.split(",") if x.strip()]
        policy_kwargs = dict(net_arch=[dict(pi=arch_list, vf=arch_list)])
    except Exception:
        policy_kwargs = dict(net_arch=[dict(pi=[256,128], vf=[256,128])])

    # checkpoint callback
    checkpoint_cb = CheckpointCallback(save_freq=args.checkpoint_freq, save_path=str(ckpt_dir), name_prefix="ppo_step")

    # create/load model
    device = args.device
    if latest_ckpt is not None:
        try:
            print("[train] Loading checkpoint with env attached...")
            model = PPO.load(str(latest_ckpt), env=env, device=device)
        except Exception as e:
            print("[train] Failed to load checkpoint, starting fresh. Error:", e)
            model = PPO(args.policy, env, verbose=1, tensorboard_log=args.tensorboard_log, policy_kwargs=policy_kwargs, device=device)
            ckpt_steps = 0
    else:
        model = PPO(args.policy, env, verbose=1, tensorboard_log=args.tensorboard_log, policy_kwargs=policy_kwargs, device=device)

    remaining = max(0, args.timesteps - ckpt_steps)
    if remaining <= 0:
        print(f"[train] Requested total timesteps ({args.timesteps}) already reached by checkpoint ({ckpt_steps}). Saving and exiting.")
        model.save(str(save_path))
        return

    print(f"[train] Training for remaining timesteps: {remaining} (checkpoint every {args.checkpoint_freq}).")
    # suppress noisy warnings
    warnings.filterwarnings("ignore")

    # run learning
    model.learn(total_timesteps=remaining, callback=checkpoint_cb)

    # final save
    print(f"[train] Training complete. Saving final policy to {save_path}")
    model.save(str(save_path))
    print("[train] Done.")

if __name__ == "__main__":
    main()
