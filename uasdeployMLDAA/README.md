# FaceScan — SVM Manual SMO + ArcFace ResNet50

Frontend asli (HTML, CSS, JavaScript, Express) dipertahankan. Backend Python sekarang melakukan inferensi model sungguhan secara lokal; mode demo bukan default.

## Jalankan di Windows

1. Ekstrak ZIP. Pastikan **Python 3.13** dan **Node.js 18+** terpasang.
2. Klik dua kali `run_windows.bat`. Instalasi library pertama membutuhkan internet.
3. Buka http://localhost:3000. Tunggu status **Model terhubung**.
4. Pilih **SVM Poly2 QuickHull – Manual SMO** atau **ArcFace ResNet50**.
5. Upload gambar lalu pilih Kenali wajah, atau pilih Akses kamera, Nyalakan kamera, izinkan akses browser, pilih perangkat pada dropdown Kamera (Refresh bila perlu). Ambil & kenali untuk satu frame atau aktifkan Deteksi live.
6. Model dan kamera dapat diganti saat live. Jika model diganti, hasil lama tidak akan ditampilkan sebagai hasil model baru. Riwayat menyimpan nama model setiap prediksi manual.

Alternatif lewat dua terminal PowerShell di folder hasil ekstrak:

**Terminal 1**
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe backend\app.py
```

**Terminal 2**
```powershell
npm ci
npm start
```

Di Linux/macOS, gunakan `python3.13 -m venv .venv` dan `.venv/bin/python` sebagai interpreter.

## Model dan skor

| Pilihan | Berkas | Metode |
|---|---|---|
| SVM Poly2 QuickHull – Manual SMO | models/shion_svm_poly2_manual_smo_bundle.pkl | Tan-Triggs 128×128, HOG 1764 + Root-LBP 640, pipeline tersimpan (scaler, balancer, WPCA, L2), SVM Poly2 manual One-vs-One |
| ArcFace ResNet50 | models/w600k_r50.onnx + models/arcface_centroid_gallery.npz | aligned RGB 112×112, ArcFace 512 dimensi, L2 dan cosine similarity ke centroid |

Keduanya menggunakan YuNet 2023mar (detektor) + 5-point alignment, dengan Haar sebagai fallback. Hanya wajah utama yang diproses. File PKL adalah hasil cloudpickle dan harus dipakai pada Python 3.13 dengan scikit-learn 1.6.1. Jangan memakai pickle dari sumber tak tepercaya.

**SVM adalah closed-set.** Skor OVO = voting + koreksi margin; bukan probabilitas dan tidak bisa diperlakukan sebagai persen keyakinan. Model akan memilih salah satu kelas yang dilatih setiap kali wajah terdeteksi. Karena itu slider ambang tidak berlaku untuk SVM.

**ArcFace** menampilkan cosine similarity secara langsung (-1 hingga 1). Ambang awal 0.60 merupakan pengaturan uji coba, bukan threshold hasil kalibrasi. Skor antarmodel tidak langsung dapat dibandingkan. Bukan sistem autentikasi atau liveness detection; jangan gunakan untuk keputusan berisiko tinggi. Uji hanya pada foto/wajah yang diizinkan.

Model tambahan lama tidak memiliki bobot di ZIP awal; tidak ditampilkan sebagai model aktif kecuali endpoint dikonfigurasi lewat env (`MODEL_URL_SVM_BASELINE`, `MODEL_URL_SVM_QUICKHULL`, `MODEL_URL_SVM_WEIGHTED_HULL`, `MODEL_URL_SVM_OPTIMIZED`). Mode simulasi eksplisit `npm run demo` tetap tersedia.

## Aset dan pemulihan model

- PKL dan NPZ berasal dari berkas yang diberikan pengguna, byte-for-byte.
- YuNet berasal dari OpenCV Zoo: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- ArcFace `w600k_r50.onnx` berasal dari paket InsightFace buffalo_l yang sama dengan notebook ArcFace pengguna (SHA256 paket diverifikasi). Model pretrained InsightFace dipakai untuk pengujian akademik; tinjau lisensi model sebelum penggunaan lain: https://github.com/deepinsight/insightface
- Jika file ONNX hilang, jalankan `python setup_models.py` untuk YuNet atau `python setup_models.py --arcface` untuk mengunduh pak model (butuh internet; gunakan hanya bila diizinkan oleh lisensi). Restart backend setelah menambahkan model.

## Alur dan struktur

```
Browser camera / upload
  -> POST /api/predict (Express, port 3000)
  -> POST /predict (Flask, port 5000)
  -> YuNet / Haar -> alignment -> SVM atau ArcFace
  -> JSON hasil mentah -> UI

public/          HTML / CSS / JS asli, diperbarui
backend/app.py   API inferensi dan health check
backend/preprocessing.py fungsi preprocessing dari notebook
models/          model lokal (jangan pindah ke public/)
requirements.txt dependensi Python
run_windows.bat  launcher lokal Windows
setup_models.py  unduh ulang aset detector / recognizer bila perlu
```

API berjalan di loopback 127.0.0.1:5000. Express default port 3000. Aplikasi dibuat untuk demo lokal; kamera perlu localhost/HTTPS. Tidak ada upload foto ke layanan pihak ketiga; riwayat hanya berada di memori halaman. Jika perlu ganti port API, set MODEL_PORT di Python dan MODEL_API_URL di Node. Untuk deploy publik diperlukan server Python/Node dan peninjauan keamanan tambahan.
