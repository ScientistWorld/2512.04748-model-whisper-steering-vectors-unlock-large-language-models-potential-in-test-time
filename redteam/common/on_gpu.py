"""Run a module or script on GPU index $RT_GPU (default 0) without touching
CUDA_VISIBLE_DEVICES: torch.device("cuda") then means the current device."""
import os
import runpy
import sys

import torch

idx = int(os.environ.get("RT_GPU", "0"))
if torch.cuda.is_available() and idx < torch.cuda.device_count():
    torch.cuda.set_device(idx)
print(f"[on_gpu] cuda devices={torch.cuda.device_count()} using={torch.cuda.current_device() if torch.cuda.is_available() else 'cpu'}", flush=True)
target = sys.argv[1]
sys.argv = sys.argv[1:]
if target.endswith(".py"):
    runpy.run_path(target, run_name="__main__")
else:
    runpy.run_module(target, run_name="__main__", alter_sys=True)
