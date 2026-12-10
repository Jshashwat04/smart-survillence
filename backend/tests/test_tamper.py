import numpy as np
import cv2

from app.ai.detector.tamper_detector import TamperDetector, COVERED, BLURRED, MOVED


def scene(shift=0):
    rng = np.random.RandomState(1)
    img = (rng.rand(120, 160, 3) * 255).astype(np.uint8)
    img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(img, (100, 100), (300, 300), (255, 255, 255), -1)
    cv2.circle(img, (450, 250), 60, (0, 0, 0), -1)
    if shift:
        img = np.roll(img, shift, axis=1)
    return img


def run(det, frame, start, seconds, step=0.5):
    out = []
    t = start
    while t < start + seconds:
        a = det.check(t, frame)
        if a:
            out.append(a.kind)
        t += step
    return out, t


def make():
    return TamperDetector(hold_seconds=2.0, warmup_seconds=3.0, cooldown_seconds=30.0)


def test_normal_scene_no_alert():
    det = make()
    out, _ = run(det, scene(), 0, 20)
    assert out == []


def test_covered_alerts_once_then_cools_down():
    det = make()
    _, t = run(det, scene(), 0, 10)
    black = np.zeros((480, 640, 3), np.uint8)
    out, t = run(det, black, t, 10)
    assert out == [COVERED]


def test_blur_alerts():
    det = make()
    _, t = run(det, scene(), 0, 10)
    blurred = cv2.GaussianBlur(scene(), (0, 0), 25)
    # keep some texture so it is not "covered"
    blurred = cv2.addWeighted(blurred, 1.0, np.tile(np.linspace(0, 80, 640).astype(np.uint8), (480, 1))[:, :, None].repeat(3, 2), 1.0, 0)
    out, _ = run(det, blurred, t, 8)
    assert BLURRED in out


def test_moved_camera_alerts():
    det = make()
    _, t = run(det, scene(), 0, 10)
    out, _ = run(det, scene(shift=80), t, 8)
    assert MOVED in out


def test_clear_cooldowns_allows_new_alert():
    det = make()
    _, t = run(det, scene(), 0, 10)
    black = np.zeros((480, 640, 3), np.uint8)
    out, t = run(det, black, t, 6)
    assert out == [COVERED]
    det.clear_cooldowns()
    out, _ = run(det, black, t, 6)
    assert out == [COVERED]


def test_hand_over_lens_smooth_but_bright_alerts():
    det = make()
    _, t = run(det, scene(), 0, 10)
    grad = np.tile(np.linspace(90, 170, 640).astype(np.uint8), (480, 1))
    smooth = np.dstack([grad, grad, grad])  # std ~23, no detail: out-of-focus hand
    out, _ = run(det, smooth, t, 8)
    assert out and out[0] in (COVERED, BLURRED)


def test_low_contrast_room_still_detects_blur():
    det = make()
    base = cv2.addWeighted(scene(), 0.4, np.full((480, 640, 3), 120, np.uint8), 0.6, 0)
    _, t = run(det, base, 0, 10)
    out, _ = run(det, cv2.GaussianBlur(base, (0, 0), 15), t, 8)
    assert BLURRED in out or COVERED in out
