"""Entry point for Air Mouse Studio."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tkinter as tk

# Enable DPI awareness before creating any Tk windows
from src.win_input import enable_dpi_awareness, get_primary_screen_size

enable_dpi_awareness()

from src.app_ui import AirMouseApp  # noqa: E402
from src.camera_engine import CameraEngine  # noqa: E402
from src.config import AppConfig  # noqa: E402
from src.model_downloader import ensure_models  # noqa: E402


def _print_download_progress(name: str, downloaded: int, total: int) -> None:
    if total > 0:
        pct = downloaded * 100.0 / total
        if downloaded == total or (downloaded % (512 * 1024)) < 65536:
            print(f"Mengunduh {name}: {pct:5.1f}% ({downloaded // 1024} / {total // 1024} KB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Air Mouse Studio")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Jalankan uji singkat kamera + MediaPipe + UI (mouse tetap pause) lalu keluar.",
    )
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    models_dir = project_dir / "models"

    print("Memeriksa model MediaPipe...")
    hand_model, face_model = ensure_models(models_dir, progress_cb=_print_download_progress)
    print(f"Model siap: {hand_model.name}, {face_model.name}")

    screen_w, screen_h = get_primary_screen_size()
    config = AppConfig(mouse_enabled=False)

    engine = CameraEngine(
        config=config,
        hand_model_path=hand_model,
        face_model_path=face_model,
        calibration_path=models_dir / "eye_calibration.json",
        screen_w=screen_w,
        screen_h=screen_h,
    )
    engine.start()

    root = tk.Tk()
    app = AirMouseApp(
        root=root,
        engine=engine,
        config=config,
        screen_w=screen_w,
        screen_h=screen_h,
        smoke_test=args.smoke_test,
    )
    root.mainloop()
    return int(app.smoke_exit_code)


if __name__ == "__main__":
    sys.exit(main())
