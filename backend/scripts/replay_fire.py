"""
Replay a video through the fire/smoke detector and print when hazards are confirmed.

Use it to tune thresholds on saved footage without starting the whole app.

Usage:
    cd backend
    python scripts/replay_fire.py path/to/video.mp4 [--weights path/to/fire_smoke.pt] [--save out.mp4]

Time follows the video clock (frame index / FPS), so results do not depend on
how fast your computer runs the model.
"""

import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ai.detector.fire_detector import FireDetector
from app.ai.rules.fire_rule import FireRule, KindParams
from app.core.config import settings


def fmt(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:05.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a video through fire/smoke detection")
    parser.add_argument("video")
    parser.add_argument("--weights", default=str(settings.get_fire_model_path()))
    parser.add_argument("--save", help="Write an annotated copy of the video here")
    args = parser.parse_args()

    detector = FireDetector(
        model_path=args.weights,
        confidence_threshold=settings.FIRE_CONFIDENCE_THRESHOLD,
        inference_width=settings.FIRE_INFERENCE_WIDTH,
        use_gpu=settings.USE_GPU,
        cpu_threads=settings.CPU_THREADS,
    )
    if not detector.load_model():
        sys.exit(detector.disabled_reason or "Could not load the fire model")

    rule = FireRule(
        fire=KindParams(settings.FIRE_WINDOW, settings.FIRE_MIN_HITS, settings.FIRE_MIN_SECONDS),
        smoke=KindParams(settings.SMOKE_WINDOW, settings.SMOKE_MIN_HITS, settings.SMOKE_MIN_SECONDS),
        confidence_thresholds={
            "fire": settings.FIRE_CONFIDENCE_THRESHOLD,
            "smoke": settings.SMOKE_CONFIDENCE_THRESHOLD,
        },
        min_area_fraction=settings.FIRE_MIN_AREA_FRACTION,
        cooldown=settings.FIRE_EVENT_COOLDOWN,
    )

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if args.save:
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    interval = settings.FIRE_CHECK_INTERVAL
    next_check, last_boxes, checks, hit_checks, events = 0.0, [], 0, 0, 0
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = index / fps
        index += 1
        if now >= next_check:
            next_check = now + interval
            last_boxes = detector.detect(frame)
            checks += 1
            hit_checks += 1 if last_boxes else 0
            for alert in rule.check(last_boxes, width, height, now=now):
                events += 1
                print(f"[{fmt(now)}] {alert.kind.upper()} CONFIRMED  "
                      f"{alert.hits}/{alert.window} checks over {alert.duration:.1f}s  "
                      f"max conf {alert.max_confidence:.2f}")
        if writer is not None:
            for det in last_boxes:
                x1, y1, x2, y2 = (int(c) for c in det.bbox)
                color = (0, 60, 255) if det.class_name == "fire" else (170, 170, 170)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{det.class_name} {det.confidence:.0%}", (x1, max(14, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            writer.write(frame)
    cap.release()
    if writer is not None:
        writer.release()
    print(f"Done: {checks} checks over {fmt(index / fps)}, {hit_checks} with detections, "
          f"{events} confirmed event(s).")


if __name__ == "__main__":
    main()
