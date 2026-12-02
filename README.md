# Threshold Face — Panduan Menjalankan

Analisis pengaruh threshold Euclidean Distance terhadap FAR/FRR (EER) pada pencocokan wajah.
Dataset yang dipakai saat ini: **data_wajah_ti** (foto webcam teman sekelas, 7 orang × 20 foto).
Dataset IMSFD tidak dipakai untuk saat ini (sebagai arsip).

> Tanda ⚠ = belum diverifikasi terhadap isi file proyek (`config.py`, `run_analysis.py`, `app.py`, `extract.js`).
> Cek dulu sebelum dijalankan.

Semua perintah dijalankan di **Command Prompt dari folder root proyek** (`threshold face`).

## 1. Persiapan

```
pip install -r requirements.txt
pip install face_recognition matplotlib pillow streamlit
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
- ⚠ Pastikan `data\labels_identitas.csv` memuat identitas `LK_P01 … HJ_P04`, bukan identitas IMSFD.

## 3. Jalur A: Python

**A1. Ekstraksi descriptor**
```
python analysis\ti_extract.py --input data\raw\data_wajah_ti --output output\data_wajah_ti
```
- Output: `embeddings.npz`, `log_ekstraksi.csv`.
- Tanpa `--input`, skrip mencari folder lama `data wajah ti` (pakai spasi) dan error.
- Grayscale dikonversi ke RGB; jika ada beberapa wajah, diambil yang terbesar.
- Cek `log_ekstraksi.csv`: `TIDAK_ADA_WAJAH` (dibuang) dan `OK_MULTI_WAJAH` (periksa visual).

**A2. FAR/FRR dan EER**
```
python analysis\ti_far_frr.py --input output\data_wajah_ti\embeddings.npz --output output\data_wajah_ti
```
- Output: `far_frr_semua.csv`, `far_frr_LK.csv`, `far_frr_HJ.csv`, `kurva_far_frr.png`, `ringkasan.txt`.
- Cocok jika jarak < threshold; rentang 0,30–1,00 langkah 0,01 (`--tmin`, `--tmax`, `--step`).

Catatan: jalur A memakai model dlib di Python, sedangkan `descriptors_ti.json` dibuat di browser (⚠ jika memang demikian). Angka kedua jalur tidak boleh dicampur.

## 4. Jalur B: Browser + Streamlit (memakai descriptors_ti.json)

**B1. Cadangkan file hasil sebelumnya** (agar tidak tertimpa)
```
copy output\far_frr_sweep.csv output\far_frr_sweep_backup.csv
copy output\kurva_far_frr.png output\kurva_far_frr_backup.png
```

**B2. (Hanya jika ekstraksi ulang diperlukan) Server lokal + ekstraksi**
```
python -m http.server 8000
```
- Buka `http://localhost:8000/web/extract.html` (ekstraksi) dan `http://localhost:8000/web/match.html` (uji).
- Membuka `http://localhost:8000` saja hanya menampilkan daftar folder (normal).
- ⚠ Simpan hasil ekstraksi sebagai `data\descriptors\descriptors_ti.json`, bukan `descriptors.json`.

**B3. Analisis dari descriptors_ti.json** ⚠
```
python analysis\run_analysis.py --help
python analysis\run_analysis.py
```
- ⚠ Pastikan `config.py`/`run_analysis.py` menunjuk ke `data\descriptors\descriptors_ti.json`.
  Jika masih menunjuk `descriptors.json`, hasilnya bukan data TI.

**B4. Dashboard Streamlit**
```
streamlit run dashboard\app.py
```
- Buka `http://localhost:8501`.
- ⚠ Pastikan `app.py` membaca `descriptors_ti.json` dan file hasil dari data TI.

## 5. Keterbatasan data_wajah_ti

- Hanya 140 gambar / 7 orang; kelompok HJ hanya 2 orang.
- Satu sesi per orang: pasangan genuine mirip, FRR cenderung terlalu optimistis.
- Hasil bersifat eksploratif; bukan dasar tunggal threshold final.
- Pastikan ada persetujuan dari subjek yang wajahnya dipakai.
