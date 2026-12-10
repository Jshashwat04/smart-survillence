"""
Fine-tune a fire/smoke detector and save candidate weights for evaluation.

Usage (run on a machine with a GPU, e.g. a free Colab session, for speed):
    cd backend
    python scripts/train_fire_model.py --data path/to/data.yaml

The dataset must be in YOLO format with classes named "fire" and "smoke"
(see docs/FIRE_DETECTION.md). The candidate is not installed automatically.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.config import settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the SentinelAI fire/smoke model")
    parser.add_argument("--data", required=True, help="Path to the dataset's data.yaml")
    parser.add_argument("--base", default=str(settings.get_model_path()),
                        help="Pretrained weights to start from (default: the main model)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="e.g. 0 for the first GPU, or cpu")
    parser.add_argument("--project", default="runs/fire", help="Where Ultralytics saves runs")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.base)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name="train",
        exist_ok=True,
    )
    best = Path(args.project) / "train" / "weights" / "best.pt"
    if not best.is_file():
        sys.exit(f"Training finished but {best} was not found")

    print(f"Candidate weights saved at {best.resolve()}")
    print("Evaluate the candidate with replay_fire.py before installing it.")


if __name__ == "__main__":
    main()
