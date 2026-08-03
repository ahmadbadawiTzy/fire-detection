# Fire Detection System

Sistem deteksi api real-time dengan fitur anti-spoofing untuk membedakan api nyata dengan foto/video.

## Fitur

- **Deteksi Api Nyata**: Menggunakan YOLO untuk mendeteksi api dengan akurasi tinggi
- **Anti-Spoofing**: Membedakan api nyata dari foto atau video dengan memeriksa:
  - Flicker (fluktuasi kecerahan)
  - Moire pattern
  - Glare
  - Saturation
- **Alarm Audio**: Text-to-speech peringatan "Peringatan, kebakaran terdeteksi"
- **Mode Debug**: Visualisasi detail analisis setiap frame
- **Progress Bar**: Menunjukkan persentase keputusan keaslian deteksi
- **Alert Banner**: Banner merah berkedip saat api terdeteksi
- **HUD Panel**: Status sistem lengkap (FPS, device, confidence, dll)
- **Screenshot**: Simpan frame dengan tekan tombol `s`
- **Adjust Confidence**: Ubah threshold confidence secara real-time

## Prerequisites

- Python 3.8+
- Webcam (kamera komputer)
- paplay (untuk alarm audio)
- pyproject.toml (opsional, untuk virtual environment)

## Instalasi

```bash
# Clone atau copy proyek
git clone [https://github.com/ahmadbadawiTzy/fire-detection.git]
cd fire-detection

# Buat virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Penggunaan

```bash
# Jalankan program
python main.py
```

### Keyboard Controls

| Key | Fungsi |
|-----|--------|
| `q` | Keluar dari program |
| `d` | Toggle mode debug |
| `m` | Mute / Unmute suara |
| `s` | Simpan screenshot ke folder `screenshots/` |
| `p` | Pause / Resume kamera |
| `h` | Toggle tampilan bantuan (help overlay) |
| `+` / `[` | Tingkat confidence + 0.05 |
| `-` / `]` | Tingkat confidence - 0.05 |

## Output

Program menampilkan window dengan:

- **HUD Panel** (kiri atas):
  - FPS & Uptime
  - Confidence threshold aktual
  - Status: `SAFE` (hijau) / `ANALYZING` (kuning) / `FIRE!` (merah, berkedip)
  - Voice status (ON/OFF)
  - Jumlah track & yang dikonfirmasi

- **Bounding box warna**:
  - **Merah**: Api yang telah dikonfirmasi (real)
  - **Oranye**: Sedang dianalisis
  - **Biru**: Deteksi palsu/foto
  - **Progress bar**: Persentase keputusan keaslian

- **Alert Banner**: Banner merah besar di bagian atas saat api terdeteksi

- **FPS**: Tampilan di kanan atas

- **Toast Notification**: Pesan singkat muncul di tengah saat aksi (screenshot, conf change)

## Model

Model dilatih menggunakan YOLO dengan dataset api. File model: `models/best(3).pt`

## Konfigurasi

Semua parameter konfigurasi terpusat di `fire_detector/config.py`:

| Parameter | Default | Deskripsi |
|-----------|---------|-----------|
| `MODEL_PATH` | `models/best(3).pt` | Path ke file model |
| `CAMERA_INDEX` | 0 | Index kamera |
| `FRAME_WIDTH` | 1280 | Lebar frame |
| `FRAME_HEIGHT` | 720 | Tinggi frame |
| `YOLO_CONF_THRESHOLD_DEFAULT` | 0.45 | Threshold confidence default |
| `LIVENESS_SCORE_THRESHOLD` | 0.62 | Threshold keaslian deteksi |
| `CONFIRM_WINDOW` | 15 | Window temporal verification |
| `IOU_MATCH_THRESHOLD` | 0.3 | Threshold IoU untuk tracking |

## File Struktur

```
fire-detection/
├── main.py              # Entry point & loop utama
├── requirements.txt     # Dependency Python
├── .gitignore           # Ignore file untuk git
├── models/              # Folder model
│   └── best(3).pt       # Model YOLO terlatih
├── screenshots/         # Folder screenshot (dibuat otomatis saat runtime)
├── README.md            # Dokumentasi
└── fire_detector/       # Paket inti aplikasi
    ├── __init__.py
    ├── config.py        # Semua konstanta & konfigurasi (dataclass)
    ├── camera.py        # Pembukaan kamera & preprocessing frame
    ├── detector.py      # Load model YOLO & inferensi
    ├── verification.py  # Anti-spoofing, liveness, tracking (FireTrack)
    ├── state.py         # State aplikasi & TrackManager
    ├── audio.py         # VoiceAlert (TTS) & AlarmPlayer (paplay)
    ├── hud.py           # Seluruh proses menggambar tampilan
    ├── performance.py   # FPS, timer, cooldown
    ├── utils.py         # Fungsi utilitas (screenshot, clip confidence)
    └── logger.py        # Konfigurasi logging
```

## License

MIT License
