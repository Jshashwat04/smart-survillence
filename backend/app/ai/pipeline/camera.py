import logging
import threading
import time
from collections import deque
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("sentinelai.camera")


class Camera:
    """Continuously capture frames while retaining only the newest one."""

    def __init__(self, source: str):
        self.source = source
        self.error_message: Optional[str] = None

        self._frame_lock = threading.Lock()
        self._capture_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._capture: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_sequence = 0
        self._capture_times: Deque[float] = deque(maxlen=30)
        self._is_webcam = source.strip().isdigit()
        self._is_file = not self._is_webcam and not source.lower().startswith(
            ("rtsp://", "rtsps://", "http://", "https://")
        )

    def start(self) -> bool:
        if self._thread and self._thread.is_alive():
            return True

        if self._is_webcam:
            capture = cv2.VideoCapture(int(self.source))
        else:
            capture = cv2.VideoCapture(self.source)

        if not capture.isOpened():
            capture.release()
            self.error_message = "Could not open video source"
            return False

        if self._is_webcam:
            try:
                logger.info(
                    "Webcam %s opened with default settings at %dx%d, %g FPS",
                    self.source,
                    int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    float(capture.get(cv2.CAP_PROP_FPS)),
                )
            except Exception:
                pass

        with self._capture_lock:
            self._capture = capture
        with self._frame_lock:
            self._capture_times.clear()
        self._stop_event.clear()
        self.error_message = None
        self._thread = threading.Thread(
            target=self._capture_loop,
            args=(capture,),
            name="camera-capture",
            daemon=True,
        )
        self._thread.start()
        return True

    def get_latest_frame(self) -> Tuple[int, Optional[np.ndarray]]:
        with self._frame_lock:
            return self._frame_sequence, self._latest_frame

    @property
    def capture_fps(self) -> float:
        with self._frame_lock:
            if len(self._capture_times) < 2:
                return 0.0
            elapsed = self._capture_times[-1] - self._capture_times[0]
            return (len(self._capture_times) - 1) / max(elapsed, 1e-6)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                logger.warning("Capture thread did not stop promptly")

    def _capture_loop(self, capture: cv2.VideoCapture) -> None:
        try:
            while not self._stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    if self._stop_event.is_set():
                        break
                    if self._is_file and capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
                        continue
                    self.error_message = "Stream ended or camera disconnected"
                    break

                with self._frame_lock:
                    self._frame_sequence += 1
                    self._latest_frame = frame
                    self._capture_times.append(time.perf_counter())
        except Exception as exc:
            self.error_message = f"Camera capture failed ({type(exc).__name__})"
            logger.error("Camera capture failed: %s", type(exc).__name__)
        finally:
            self._release_capture(capture)

    def _release_capture(self, expected: Optional[cv2.VideoCapture] = None) -> None:
        with self._capture_lock:
            capture = self._capture
            if capture is None or (expected is not None and capture is not expected):
                return
            self._capture = None
        capture.release()
