"""Print machine resources and package versions; check share access (folder listing only)."""
import importlib
import os
import platform
import sys

import psutil

from pcgrade.utils.config import load_config

print(f"python   {sys.version.split()[0]}  ({platform.platform()})")
vm = psutil.virtual_memory()
print(f"RAM      {vm.total / 2**30:.1f} GB total, {vm.available / 2**30:.1f} GB free")
print(f"CPU      {psutil.cpu_count(logical=False)} physical / {psutil.cpu_count()} logical cores")

for mod in ["numpy", "scipy", "pandas", "openpyxl", "sklearn", "SimpleITK", "skimage", "monai", "timm", "torch"]:
    try:
        m = importlib.import_module(mod)
        print(f"{mod:10s} {getattr(m, '__version__', '?')}")
    except Exception as exc:  # noqa: BLE001
        print(f"{mod:10s} MISSING ({exc.__class__.__name__})")

try:
    import torch

    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU      {p.name}, {p.total_memory / 2**30:.1f} GB")
    else:
        print("GPU      none (CPU torch) - fine for step 1")
except ImportError:
    pass

cfg = load_config("paths")
root = cfg["mri_root"]
try:
    n = sum(1 for e in os.scandir(root) if e.name.lower().endswith(".mat"))
    print(f"MRI      folder reachable, {n} .mat files in {root}")
except OSError as exc:
    print(f"MRI      folder NOT reachable ({exc.__class__.__name__}): {root} (VPN or log-in needed for the share)")
