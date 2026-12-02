import argparse, math, re, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

EKS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLIT = {"train", "test", "val", "training", "testing", "validation"}
SUBSET_KE_GRUP = {"A1": "Laki-laki", "A2": "Laki-laki", "B1": "Perempuan berhijab"}   # sesuai pengamatan folder IMSFD
GRUP_FOLDER = {"Laki-laki": "L", "Perempuan tanpa hijab": "PT", "Perempuan berhijab": "PH"}
GRUP_LABEL = {"L": ("L", "tidak"), "PT": ("P", "tidak"), "PH": ("P", "ya")}
MAKS_PER_KONDISI = 18   # samakan dengan MAX_FOTO_PER_KONDISI di config.py


def urut(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(p))]


def foto_di(d):
    return sorted((p for p in Path(d).rglob("*") if p.suffix.lower() in EKS), key=urut)


def merata(lst, n):
    if len(lst) <= n:
        return list(lst)
    return [lst[i] for i in np.linspace(0, len(lst) - 1, n).round().astype(int)]


def brightness(p):
    try:
        with Image.open(p) as im:
            im = im.convert("L"); im.thumbnail((96, 96))
            a = np.asarray(im, dtype=np.float32); h, w = a.shape
            m = a[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
            return float(m.mean()) if m.size else None
    except Exception:
        return None

def kumpul_imsfd(root):
    root = Path(root); hasil, yatim = {}, []
    for p in foto_di(root):
        parts = (root.name,) + p.relative_to(root).parts[:-1]
        sub = next((x for x in parts if x.upper() in SUBSET_KE_GRUP), None)
        if sub is None:
            continue
        sisa = [x for x in parts[parts.index(sub) + 1:] if x.lower() not in SPLIT]
        if not sisa:
            yatim.append(p); continue
        hasil.setdefault((SUBSET_KE_GRUP[sub.upper()], f"{sub.upper()}-{sisa[0]}"), []).append(p)
    if yatim:
        sys.exit(f"{len(yatim)} foto IMSFD tidak berada di folder identitas, contoh: {yatim[0]}\n"
                 "Kirim hasil `find <folder IMSFD> -maxdepth 4 -type d | head -30` agar aturan identitas disesuaikan.")
    return hasil


def kumpul_ilfw(root, daftar, min_foto):
    hasil = {}
    for nama in daftar:
        f = foto_di(Path(root) / nama)
        if len(f) < min_foto:
            print(f"[LEWATI] ILFW/{nama}: {len(f)} foto (< {min_foto})"); continue
        hasil[("Perempuan tanpa hijab", f"ILFW-{nama}")] = f
    return hasil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imsfd", required=True)
    ap.add_argument("--ilfw", default=None)
    ap.add_argument("--ilfw-list", default=None, help="txt: satu nama folder identitas ILFW (perempuan tanpa hijab) per baris")
    ap.add_argument("--out", default="data/raw/terpilih")
    ap.add_argument("--label", default="data/labels_identitas.csv")
    ap.add_argument("--per-cell", type=int, default=375, help="target gambar per (kelompok x cahaya); 4 sel x 375 = 1500")
    ap.add_argument("--kandidat", type=int, default=80, help="foto kandidat per identitas yang dihitung brightness-nya")
    ap.add_argument("--min-foto", type=int, default=20)
    ap.add_argument("--ambang", type=float, default=None, help="ambang brightness 0-255; default median semua kandidat")
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} sudah berisi file. Hapus/ganti nama dulu agar tidak tercampur.")
    ident = kumpul_imsfd(a.imsfd)
    if a.ilfw and a.ilfw_list:
        daftar = [x.strip() for x in Path(a.ilfw_list).read_text(encoding="utf-8").splitlines() if x.strip()]
        ident.update(kumpul_ilfw(a.ilfw, daftar, a.min_foto))

    baris = []
    for (grup, idn), files in ident.items():
        for p in merata(files, a.kandidat):
            b = brightness(p)
            if b is not None:
                baris.append((grup, idn, p, b))
    df = pd.DataFrame(baris, columns=["grup", "id", "path", "b"])
    ambang = a.ambang if a.ambang is not None else float(df["b"].median())
    df["cahaya"] = np.where(df["b"] >= ambang, "terang", "gelap")
    print(f"Ambang brightness = {ambang:.1f}\nMedian brightness per kelompok:\n{df.groupby('grup')['b'].median().round(1).to_string()}\n")

    n_id = df.groupby("grup")["id"].nunique()
    kuota = {g: min(MAKS_PER_KONDISI, math.ceil(a.per_cell / n)) for g, n in n_id.items()}
    print("Identitas per kelompok:", n_id.to_dict(), "| kuota foto/identitas/cahaya:", kuota)

    label = []
    for (grup, idn, cah), sub in df.groupby(["grup", "id", "cahaya"]):
        for k, p in enumerate(merata(sub["path"].tolist(), kuota[grup]), 1):
            d = out / GRUP_FOLDER[grup] / idn; d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, d / f"{cah}_x_{k:04d}{p.suffix.lower()}")
    for grup, idn in df[["grup", "id"]].drop_duplicates().itertuples(index=False):
        g, h = GRUP_LABEL[GRUP_FOLDER[grup]]
        label.append({"id": f"{GRUP_FOLDER[grup]}/{idn}", "gender": g, "hijab": h})
    Path(a.label).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(label).to_csv(a.label, index=False)

    n = [(g, c, len(list((out / GRUP_FOLDER[g]).rglob(f"{c}_*")))) for g in n_id.index for c in ("terang", "gelap")]
    print("\nHasil (kelompok, cahaya, jumlah gambar):")
    for g, c, k in n:
        print(f"  {g:24s} {c:7s} {k:5d}" + ("   <-- di bawah target" if k < 0.8 * a.per_cell else ""))
    print(f"Total gambar: {sum(k for *_, k in n)} | identitas: {len(label)} | label ditulis ke {a.label}")


main()