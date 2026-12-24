"""Atomic downloader for official MediaPipe Tasks vision models."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional
import urllib.request

HAND_MODEL_NAME = "hand_landmarker.task"
FACE_MODEL_NAME = "face_landmarker.task"

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)


def _download_atomic(
    url: str,
    dest: Path,
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "AirMouseStudio/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            with open(part_path, "wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(dest.name, downloaded, total)
        if downloaded <= 0:
            raise RuntimeError(f"Unduhan kosong dari {url}")
        os.replace(part_path, dest)
    except Exception:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        raise


def ensure_models(
    models_dir: Path | str,
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
) -> tuple[Path, Path]:
    """Ensure hand and face MediaPipe task bundles exist locally."""
    base = Path(models_dir)
    base.mkdir(parents=True, exist_ok=True)
    hand_path = base / HAND_MODEL_NAME
    face_path = base / FACE_MODEL_NAME

    if not hand_path.exists() or hand_path.stat().st_size < 100_000:
        _download_atomic(HAND_MODEL_URL, hand_path, progress_cb)
    if not face_path.exists() or face_path.stat().st_size < 100_000:
        _download_atomic(FACE_MODEL_URL, face_path, progress_cb)

    return hand_path, face_path
