"""
Build a YOLO train/val dataset from the answers given on the dashboard.

Usage (from backend/, venv active):
    python scripts/export_fire_dataset.py
    python scripts/export_fire_dataset.py --val-fraction 0.2 --out ../datasets/fire_feedback/export

Then upload the export folder to Colab (or any GPU machine) and run
    python scripts/train_fire_model.py --data <export>/data.yaml --base ../models/fire_smoke.pt

Notes:
- Samples captured within the same few minutes go to the same split, so near-identical
  frames never end up in both train and val (which would make results look too good).
- "negative" samples (false alarms, on-screen fire) get an empty label file: they teach
  the model what is NOT fire.
- Only boxes of the alert's own kind (fire or smoke) are labelled. If a frame shows
  both and only one was labelled, the other is treated as background by the trainer.
"""
import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.config import settings
from app.services.feedback_dataset import is_screen_sample, screen_label_lines

GROUP_SECONDS = 300


def _group_key(meta: dict) -> int:
    try:
        from datetime import datetime
        return int(datetime.fromisoformat(meta["event_time"]).timestamp() // GROUP_SECONDS)
    except Exception:
        return hash(meta.get("stem", ""))


def _is_val(group: int, fraction: float) -> bool:
    return (group * 2654435761 % 1000) / 1000.0 < fraction


def main() -> None:
    root_default = settings.resolve_path(settings.FEEDBACK_DATASET_DIR)
    parser = argparse.ArgumentParser(description="Export answered alerts as a YOLO dataset")
    parser.add_argument("--src", default=str(root_default), help="Feedback dataset folder")
    parser.add_argument("--out", default=None, help="Export folder (default: <src>/export)")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument(
        "--no-screen-class", action="store_true",
        help="Treat fire-on-a-screen frames as plain background instead of class screen_fire",
    )
    args = parser.parse_args()

    src = Path(args.src)
    out = Path(args.out) if args.out else src / "export"
    metas = []
    for path in sorted((src / "meta").glob("*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if (src / meta["image"]).exists() and (src / "labels" / f"{meta['stem']}.txt").exists():
            metas.append(meta)
    if not metas:
        print("No answered alerts with saved frames yet. Press Correct / False alarm on some alerts first.")
        return

    if out.exists():
        shutil.rmtree(out)  # only ever the export folder, which is rebuilt from the sources
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)

    counts = Counter()
    for meta in metas:
        split = "val" if _is_val(_group_key(meta), args.val_fraction) else "train"
        shutil.copy2(src / meta["image"], out / "images" / split / f"{meta['stem']}.jpg")
        label_out = out / "labels" / split / f"{meta['stem']}.txt"
        if not args.no_screen_class and is_screen_sample(meta):
            lines = screen_label_lines(meta)
            label_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            counts[(split, "screen_fire")] += 1
        else:
            shutil.copy2(src / "labels" / f"{meta['stem']}.txt", label_out)
            counts[(split, meta["training_use"])] += 1

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: smoke\n  1: fire\n  2: screen_fire\n",
        encoding="utf-8",
    )

    print(f"Exported {len(metas)} samples to {out}")
    for split in ("train", "val"):
        print(
            f"  {split}: {counts[(split, 'positive')]} positive, "
            f"{counts[(split, 'screen_fire')]} screen_fire, {counts[(split, 'negative')]} negative"
        )
    if sum(counts[("val", k)] for k in ("positive", "negative", "screen_fire")) == 0:
        print("  Warning: the validation set is empty. Collect more samples over different times.")
    print("Rough guide: ~100 samples to tune thresholds, 300-500 to start fine-tuning, 1000+ for a good model.")


if __name__ == "__main__":
    main()
