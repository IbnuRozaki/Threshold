from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DESCRIPTOR_PATH = ROOT / "data" / "descriptors" / "descriptors.json"
OUTPUT_DIR = ROOT / "output"

KANDIDAT_THRESHOLD = [0.3, 0.4, 0.5, 0.6, 0.7]
SWEEP_MIN, SWEEP_MAX, SWEEP_STEP = 0.10, 1.00, 0.005
LITERATUR_RANGE = (0.4, 0.6)

MAX_IMPOSTOR = 500_000
SEED = 42

# --- Dataset IMSFD: 3 kelompok x 2 kondisi cahaya ---
LABEL_PATH = ROOT / "data" / "labels_identitas.csv"   # kolom: id, gender (L/P), hijab (ya/tidak)
GRUP_URUT = ["Laki-laki", "Perempuan tanpa hijab", "Perempuan berhijab"]
CAHAYA_URUT = ["terang", "gelap"]
AMBANG_CAHAYA = None        # None = median brightness; atau angka 0-255
MAX_FOTO_PER_KONDISI = 11   # per siswa per cahaya (kurangi near-duplicate frame video)
MAX_GAMBAR = 4000           # batas aman all-pairs
EXPECTED_IDENTITAS = 68     # jumlah identitas IMSFD
MIN_SISWA_PER_KELOMPOK = 5