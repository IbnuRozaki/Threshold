# Threshold Face — Panduan Menjalankan

Analisis pengaruh threshold Euclidean Distance terhadap FAR/FRR (EER) pada pencocokan wajah.
Dataset yang dipakai: **data_wajah_ti** (foto webcam teman sekelas, 7 orang × 20 foto).
Dataset IMSFD sudah tidak dipakai dan sudah dihapus dari struktur proyek.

> Tanda ⚠ = belum diverifikasi terhadap isi file proyek (`config.py`, `run_analysis.py`, `app.py`, `extract.js`).
> Cek dulu sebelum dijalankan.

Semua perintah dijalankan di **Command Prompt dari folder root proyek** (`threshold face`).

## Struktur folder

```
threshold face/
├── analysis/      # config.py, metrics.py, pairs.py, run_analysis.py, ti_extract.py, ti_far_frr.py
├── dashboard/     # app.py (Streamlit)
├── data/
│   ├── descriptors/descriptors_ti.json
│   ├── raw/data_wajah_ti/      # HJ_P06, HJ_P07, LK_P01 … LK_P05
│   ├── data wajah ti.zip
│   └── labels_identitas.csv
├── output/        # embeddings.npz, far_frr_*.csv, kurva_far_frr.png, log_ekstraksi.csv, ringkasan.txt
├── web/           # extract.html/js/css, match.html/js
├── README.md
└── requirements.txt
```

## 1. Persiapan

```
pip install -r requirements.txt
```

- `face_recognition` butuh `dlib`. Jika gagal build di Windows:
  `pip install dlib-bin` lalu `pip install --no-deps face_recognition face_recognition_models`.

## 2. Cek data

```
dir data\raw\data_wajah_ti
dir data\descriptors
```

- Harus ada 7 subfolder berawalan `LK_` (laki-laki) atau `HJ_` (perempuan berhijab), masing-masing 20 PNG.
- `descriptors_ti.json` harus ada. Awalan `LK`/`HJ` dipakai sebagai penanda kelompok.
- ⚠ Pastikan `data\labels_identitas.csv` memuat identitas `LK_P01 … HJ_P07`, bukan identitas lama.

## 3. Jalur A: Python

**A1. Ekstraksi descriptor**
```
python analysis\ti_extract.py --input data\raw\data_wajah_ti --output output
```
- Output: `output\embeddings.npz`, `output\log_ekstraksi.csv`.
- Tanpa `--input`, skrip mencari folder lama `data wajah ti` (pakai spasi) dan error.
- Grayscale dikonversi ke RGB; jika ada beberapa wajah, diambil yang terbesar.
- Cek `log_ekstraksi.csv`: `TIDAK_ADA_WAJAH` (dibuang) dan `OK_MULTI_WAJAH` (periksa visual).

**A2. FAR/FRR dan EER**
```
python analysis\ti_far_frr.py --input output\embeddings.npz --output output
```
- Output: `far_frr_semua.csv`, `far_frr_LK.csv`, `far_frr_HJ.csv`, `kurva_far_frr.png`, `ringkasan.txt` (semua di `output\`).
- Cocok jika jarak < threshold; rentang 0,30–1,00 langkah 0,01 (`--tmin`, `--tmax`, `--step`).

Catatan: jalur A memakai model dlib di Python, sedangkan `descriptors_ti.json` dibuat di browser (⚠ jika memang demikian). Angka kedua jalur tidak boleh dicampur.

## 4. Jalur B: Browser + Streamlit (memakai descriptors_ti.json)

**B1. Server lokal + ekstraksi (hanya jika ekstraksi ulang diperlukan)**
```
python -m http.server 8000
```
- Buka `http://localhost:8000/web/extract.html` (ekstraksi) dan `http://localhost:8000/web/match.html` (uji).
- Membuka `http://localhost:8000` saja hanya menampilkan daftar folder (normal).
- ⚠ Simpan hasil ekstraksi sebagai `data\descriptors\descriptors_ti.json`.

**B2. Analisis dari descriptors_ti.json** ⚠
```
python analysis\run_analysis.py --help
python analysis\run_analysis.py
```
- ⚠ Pastikan `config.py`/`run_analysis.py` menunjuk ke `data\descriptors\descriptors_ti.json`
  dan menulis hasil ke `output\`.
- Hasil jalur B dan jalur A sama-sama ditulis ke `output\`, sehingga file bisa saling menimpa.
  Salin hasil salah satu jalur ke folder lain sebelum menjalankan jalur lainnya.

**B3. Dashboard Streamlit**
```
streamlit run dashboard\app.py
```
- Buka `http://localhost:8501`.
- ⚠ Pastikan `app.py` membaca `descriptors_ti.json` dan file hasil di `output\`.

## 5. Keterbatasan data_wajah_ti

- Hanya 140 gambar / 7 orang; kelompok HJ hanya 2 orang.
- Satu sesi per orang: pasangan genuine mirip, FRR cenderung terlalu optimistis.
- Hasil bersifat eksploratif; bukan dasar tunggal threshold final.
- Pastikan ada persetujuan dari subjek yang wajahnya dipakai.
