"""Cheap geometric check: does a fire box sit inside a screen-like frame?

A phone, laptop or monitor showing a fire video is a bright picture surrounded
by long, straight, roughly parallel edges (the bezel). A real flame in a room
has no such pair of straight edges hugging it. This is used as a second opinion
when the object detector fails to name the device.
"""
from typing import Sequence

import cv2
import numpy as np

# Edge lines closer than this (as a fraction of the fire box height) to the
# fire box border are ignored, so the box's own outline is never mistaken for a bezel.
_MIN_GAP = 0.12
_MAX_GAP = 1.6
_MAX_TILT_DEGREES = 20.0
_MIN_LINE_COVERAGE = 0.7  # line length as a fraction of the fire box width/height


def _lines_on_both_sides(
    lines: np.ndarray,
    box: Sequence[float],
    horizontal: bool,
) -> bool:
    x1, y1, x2, y2 = box
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    near_side = False
    far_side = False
    for lx1, ly1, lx2, ly2 in lines:
        dx, dy = lx2 - lx1, ly2 - ly1
        length = float(np.hypot(dx, dy))
        angle = abs(np.degrees(np.arctan2(dy, dx)))
        angle = min(angle, 180.0 - angle)  # 0 = horizontal
        if horizontal:
            if angle > _MAX_TILT_DEGREES or length < _MIN_LINE_COVERAGE * box_w:
                continue
            mid = (ly1 + ly2) / 2.0
            span = box_h
            lo, hi = y1, y2
            overlaps = min(max(lx1, lx2), x2) - max(min(lx1, lx2), x1) > 0
        else:
            if abs(90.0 - angle) > _MAX_TILT_DEGREES or length < _MIN_LINE_COVERAGE * box_h:
                continue
            mid = (lx1 + lx2) / 2.0
            span = box_w
            lo, hi = x1, x2
            overlaps = min(max(ly1, ly2), y2) - max(min(ly1, ly2), y1) > 0
        if not overlaps:
            continue
        before = lo - mid
        after = mid - hi
        if _MIN_GAP * span <= before <= _MAX_GAP * span:
            near_side = True
        if _MIN_GAP * span <= after <= _MAX_GAP * span:
            far_side = True
    return near_side and far_side


def looks_like_screen_bezel(frame: np.ndarray, bbox: Sequence[float]) -> bool:
    """True when straight edges enclose the fire box on opposing sides.

    Requires a pair of long parallel edges above/below the box AND a pair
    left/right of it. Returns False on any problem, so a real fire is never
    hidden by an error here.
    """
    try:
        frame_h, frame_w = frame.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox]
        box_w, box_h = x2 - x1, y2 - y1
        if box_w < 8 or box_h < 8:
            return False

        pad_x, pad_y = box_w * 2.0, box_h * 2.0
        left = max(0, int(x1 - pad_x))
        top = max(0, int(y1 - pad_y))
        right = min(frame_w, int(x2 + pad_x))
        bottom = min(frame_h, int(y2 + pad_y))
        if right - left < 16 or bottom - top < 16:
            return False

        gray = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, 40, 120)
        min_len = int(min(box_w, box_h) * _MIN_LINE_COVERAGE)
        found = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=30,
            minLineLength=max(10, min_len),
            maxLineGap=6,
        )
        if found is None:
            return False

        lines = found.reshape(-1, 4).astype(np.float32)
        local_box = (x1 - left, y1 - top, x2 - left, y2 - top)
        return _lines_on_both_sides(lines, local_box, True) and _lines_on_both_sides(
            lines, local_box, False
        )
    except Exception:
        return False


def looks_like_big_screen(frame: np.ndarray, bbox: Sequence[float]) -> bool:
    """True when the fire sits inside one large bright rectangle with a dark bezel around it.

    Catches a phone/laptop held so close that it fills much of the picture, where the
    object detector cannot recognise the device. Strict on purpose: the bright region must
    contain the fire box, cover >= 12% of the frame, be nearly a perfect upright rectangle,
    and be dark-framed on at least two sides. Returns False on any problem.
    """
    try:
        frame_h, frame_w = frame.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (7, 7), 0)
        band = max(6, int(0.04 * min(frame_w, frame_h)))
        for threshold in (70, 100, 130):
            mask = (gray > threshold).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 0.12 * frame_w * frame_h or area > 0.95 * frame_w * frame_h:
                    continue
                if cv2.pointPolygonTest(contour, (cx, cy), False) < 0:
                    continue
                (_, _), (rect_w, rect_h), angle = cv2.minAreaRect(contour)
                if rect_w < 1 or rect_h < 1 or area / (rect_w * rect_h) < 0.82:
                    continue
                tilt = abs(angle) % 90
                if min(tilt, 90 - tilt) > 15:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                inside = float(gray[y:y + h, x:x + w].mean())
                sides = (
                    gray[max(0, y - band):y, x:x + w],
                    gray[y + h:min(frame_h, y + h + band), x:x + w],
                    gray[y:y + h, max(0, x - band):x],
                    gray[y:y + h, x + w:min(frame_w, x + w + band)],
                )
                dark = sum(1 for s in sides if s.size > 20 and float(s.mean()) < 0.55 * inside and float(s.std()) < 35)
                if dark >= 2:
                    return True
        return False
    except Exception:
        return False
