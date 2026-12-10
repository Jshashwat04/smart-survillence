"""
Download the configured Ultralytics YOLO model weights for SentinelAI.

Usage:
    cd backend
    python scripts/download_model.py
"""

import sys
import os
import shutil
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.config import settings


def download_model():
    model_path = settings.get_model_path()
    models_dir = model_path.parent
    models_dir.mkdir(parents=True, exist_ok=True)

    if model_path.exists():
        size_mb = model_path.stat().st_size / 1024 / 1024
        print(f"✓ Model already exists: {model_path} ({size_mb:.1f} MB)")
        return

    model_name = model_path.name
    print(f"Downloading {model_name} to {model_path}...")

    try:
        from ultralytics import YOLO
        model = YOLO(model_name)
        downloaded_path = Path(model.ckpt_path)
        if not downloaded_path.is_file():
            raise FileNotFoundError(f"Ultralytics did not create weights at {downloaded_path}")
        if downloaded_path.resolve() != model_path.resolve():
            shutil.move(downloaded_path, model_path)
        print(f"✓ Model downloaded to: {model_path}")
    except Exception as e:
        print(f"\n✗ Auto-download failed: {e}")
        print("\nManual download:")
        print(f"  1. Go to: https://github.com/ultralytics/assets/releases")
        print(f"  2. Download: {model_name}")
        print(f"  3. Place it at: {model_path.absolute()}")
        sys.exit(1)


if __name__ == "__main__":
    download_model()
