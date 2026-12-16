"""Unified VideoSource interface (T1).

Supports:
- Laptop webcam or USB/virtual mobile camera (DroidCam / Iriun) via integer index (e.g. "0", "1").
- Mobile IP camera stream via URL (e.g. "http://192.168.1.5:8080/video", "rtsp://...").
- Video files (.mp4, .avi, .mov, .mkv).
- Image folders (sorted list of images) or a single image file.

Every frame returned by read() is normalised to the target resolution (default 1280x720),
so the whole pipeline always runs at the size the project specifies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def fit_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Return frame resized to (width, height) if its size differs; otherwise unchanged."""
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


class VideoSource:
    """Single interface to read frames from camera, IP stream, video file, or image folder."""

    def __init__(
        self,
        source: Union[int, str, Path] = 0,
        width: int = 1280,
        height: int = 720,
        mirror: bool = False,
        loop: bool = False,
    ) -> None:
        self.raw_source = source
        self.target_width = width
        self.target_height = height
        self.mirror = mirror
        self.loop = loop

        self.cap: Optional[cv2.VideoCapture] = None
        self.image_paths: list[Path] = []
        self.image_index: int = 0
        self.source_type: str = "unknown"
        self.frame_count: int = 0
        # Resolution reported by the capture device itself (0x0 for image sources).
        self.reported_size: Tuple[int, int] = (0, 0)

        self._open()

    def _open(self) -> None:
        src = self.raw_source

        # Case 1: integer camera index (passed as int or numeric string like "0", "1")
        if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
            cam_idx = int(src)
            self.source_type = "camera"
            self.cap = cv2.VideoCapture(cam_idx)
            if not self.cap.isOpened():
                raise RuntimeError(
                    f"Could not open camera index {cam_idx}. "
                    "Make sure the webcam or DroidCam/Iriun is connected."
                )
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
            self._read_reported_size()
            return

        src_str = str(src)

        # Case 2: Mobile IP camera stream (HTTP / RTSP)
        if src_str.startswith(("http://", "https://", "rtsp://")):
            self.source_type = "stream"
            self.cap = cv2.VideoCapture(src_str)
            if not self.cap.isOpened():
                raise RuntimeError(
                    f"Could not open network camera stream: {src_str}. "
                    "Verify phone and laptop are on the same Wi-Fi."
                )
            self._read_reported_size()
            return

        path = Path(src_str)
        if not path.exists():
            raise FileNotFoundError(f"Video source not found: {path}")

        # Case 3: Folder of images (e.g., snapshots folder)
        if path.is_dir():
            self.source_type = "image_folder"
            self.image_paths = sorted(
                p for p in path.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not self.image_paths:
                raise RuntimeError(f"No supported images found in folder: {path}")
            return

        # Case 4: Single image file
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            self.source_type = "image_file"
            self.image_paths = [path]
            return

        # Case 5: Video file (.mp4, .avi, etc.)
        self.source_type = "video_file"
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video file: {path}")
        self._read_reported_size()

    def _read_reported_size(self) -> None:
        if self.cap is None:
            return
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.reported_size = (w, h)

    @property
    def size_matches_target(self) -> bool:
        """True if the device delivers exactly the requested resolution (no resize needed)."""
        return self.reported_size == (self.target_width, self.target_height)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the next BGR frame at the target resolution. Returns (ok, frame)."""
        frame: Optional[np.ndarray] = None

        if self.source_type in ("image_folder", "image_file"):
            if self.image_index >= len(self.image_paths):
                if self.loop and self.image_paths:
                    self.image_index = 0
                else:
                    return False, None
            img_path = self.image_paths[self.image_index]
            frame = cv2.imread(str(img_path))
            self.image_index += 1
            if frame is None:
                return False, None
        else:
            if self.cap is None:
                return False, None
            ok, frame = self.cap.read()
            if not ok or frame is None:
                if self.loop and self.source_type == "video_file":
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self.cap.read()
                    if not ok or frame is None:
                        return False, None
                else:
                    return False, None

        frame = fit_frame(frame, self.target_width, self.target_height)
        if self.mirror:
            frame = cv2.flip(frame, 1)

        self.frame_count += 1
        return True, frame

    @property
    def current_label(self) -> str:
        """Human-readable label for the current frame/source."""
        if self.source_type in ("image_folder", "image_file") and self.image_paths:
            idx = max(0, min(self.image_index - 1, len(self.image_paths) - 1))
            return self.image_paths[idx].name
        return f"{self.source_type}:{self.raw_source}"

    def release(self) -> None:
        """Release underlying OpenCV capture resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
