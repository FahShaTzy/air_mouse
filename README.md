# Air Mouse Studio

Kontrol mouse Windows real-time pakai webcam biasa dengan 3 mode: **Tangan**, **Mata / Kepala**, dan **Hybrid (ala Apple Vision Pro)**.

## Cara Menjalankan
Klik dua kali [`jalankan_air_mouse.bat`](jalankan_air_mouse.bat) atau jalankan di PowerShell:
```powershell
.\.venv\Scripts\python.exe main.py
```

Aplikasi selalu mulai dalam kondisi **PAUSE** demi keamanan. Tekan tombol **AKTIFKAN MOUSE (F8)** atau tekan `F8` dari mana saja untuk mulai menggerakkan kursor.

## Hotkey Global & Keamanan
- **`F8`**: Aktifkan / Pause kontrol mouse kamera.
- **`F9`**: Ganti mode (`Tangan` → `Mata` → `Hybrid`).
- **`Ctrl + Shift + Q`**: Emergency stop (langsung pause + lepas klik).
- **Auto-Yield**: Jika mouse fisik kamu digerakkan tiba-tiba, kontrol kamera otomatis pause sementara (~1,4 detik) dan melepas semua tombol yang sedang ditekan.

## 3 Mode Kontrol

### 1. Mode Tangan (Anti-Pinch-Drift)
Titik kursor diambil dari **pangkal telunjuk / tengah telapak**, bukan ujung telunjuk, sehingga kursor tidak meleset turun saat melakukan *pinch*.
- **Absolut (ROI)** atau **Relatif (Touchpad)** dengan akselerasi.
- **Klik kiri:** *Pinch* jempol + telunjuk.
- **Double klik:** *Pinch* cepat 2×.
- **Drag & Drop:** *Pinch* lalu tahan (> 0,26 detik) sambil menggeser.
- **Klik kanan:** *Pinch* jempol + jari tengah.
- **Scroll:** Pose *Peace* (✌️) lalu gerakkan naik/turun.
- **Pause / Clutch:** Kepalkan tangan (berguna untuk mengistirahatkan tangan atau reposisi di mode touchpad).
- **Air Shortcuts (opsional):**
  - *Shaka* (🤙) naik/turun → Volume Up/Down.
  - *Rock* (🤘) tahan sebentar → Play/Pause media.
  - 3 jari *swipe* kiri/kanan → Back / Forward (`Alt+Left` / `Alt+Right`).

### 2. Mode Mata / Kepala (Hands-Free)
1. Pilih mode **Mata**.
2. Klik **Kalibrasi 5-Titik**, lalu ikuti 5 titik lingkaran di layar dengan pandangan mata + sedikit gerakan kepala (hasil disimpan di `models/eye_calibration.json`).
- **Klik kiri:** *Dwell Click* (tahan pandangan pada titik target) atau **kedip mata kiri sengaja** (*left wink*).
- **Klik kanan:** **Kedip mata kanan sengaja** (*right wink*).
- **Drag & Drop:** Buka mulut sebentar untuk toggle tahan/lepas klik kiri.
- **Scroll:** Angkat alis lalu angguk/tengadah ringan.
- Kedip normal dua mata otomatis diabaikan dan membekukan posisi kursor sesaat agar tidak melompat.

### 3. Mode Hybrid (Ala Vision Pro)
- **Macro Jump:** Arahkan pandangan ke area layar yang jauh dan diam sejenak → kursor "melompat" halus ke area tersebut.
- **Micro Aim:** Geser tangan santai (otomatis mode touchpad halus) untuk membidik tombol kecil secara presisi.
- Semua klik, drag, scroll, dan *air shortcut* tetap memakai tangan.
- Jika tangan tidak terdeteksi, kursor otomatis kembali mengikuti mata secara perlahan.

## Struktur Proyek
- `main.py` — Entry point (DPI-aware, auto-download model `.task`, UI).
- `src/config.py` — Konfigurasi, enum mode, dan struktur event/snapshot.
- `src/smoothing.py` — *One Euro Filter* 1D/2D, hysteresis, dan *DwellDetector*.
- `src/win_input.py` — Win32 `SendInput`, normalisasi multi-monitor, auto-yield, hotkey poller.
- `src/hand_tracker.py` — Logika gestur tangan & wrapper `HandLandmarker`.
- `src/eye_tracker.py` — Ekstraksi iris/kepala, kalibrasi ridge 5-titik & wrapper `FaceLandmarker`.
- `src/hybrid_controller.py` — Fusi mata (macro jump) + tangan (micro aim).
- `src/camera_engine.py` — Thread kamera zero-lag & pemrosesan real-time.
- `src/hud_overlay.py` — Overlay ring kursor transparan click-through.
- `src/calibration_ui.py` — Layar kalibrasi mata 5-titik fullscreen.
- `src/app_ui.py` — Control Center gelap Tkinter.
- `tests/test_core.py` — Unit test otomatis seluruh filter, gestur, kalibrasi, hybrid, dan struct Win32.
