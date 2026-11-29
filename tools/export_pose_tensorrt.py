"""Build the TensorRT pose engine for this machine's GPU.

The recipe lives in core/trt_engine.py so every GPU worker builds an identical
engine - the same dynamic shape, the same fp16 fallback -
rather than keeping a second copy of it that drifts.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Run as "python tools\export_pose_tensorrt.py" the project root is not on the
# import path, and the first import failed with "No module named 'core'"
# (owner's PC, 2026-11-29). The other tools add it the same way.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import SETTINGS  # noqa: E402
from core.trt_engine import build_pose_engine, engine_size, gpu_slug  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(f"Exporting WarriorIQ pose model to TensorRT for {gpu_slug()} at imgsz {engine_size()}…")
    destination = build_pose_engine(SETTINGS.pose_model_engine)
    print("TensorRT engine ready:", destination)
    print("Restart WarriorIQ. It will automatically prefer this engine.")


if __name__ == "__main__":
    main()
