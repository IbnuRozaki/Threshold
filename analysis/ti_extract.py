import argparse
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image
import face_recognition


def urut_alami(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def muat_rgb(path: Path) -> np.ndarray:
    # Gambar dataset ini grayscale (mode L); model butuh 3 channel RGB.
    return np.array(Image.open(path).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=r"data/raw/data_wajah_ti")
    ap.add_argument("--output", default=r"output/data_wajah_ti")
    ap.add_argument("--upsample", type=int, default=1,
                    help="naikkan (mis. 2) jika banyak wajah tidak terdeteksi; lebih lambat")
    args = ap.parse_args()

    src, out = Path(args.input), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    folders = sorted([d for d in src.iterdir() if d.is_dir()], key=lambda d: d.name)
    if not folders:
        raise SystemExit(f"Tidak ada subfolder di {src}")

    emb, labels, groups, files = [], [], [], []
    log = []
    for d in folders:
        grup = d.name.split("_")[0]  # LK / HJ
        gambar = sorted(d.glob("*.png"), key=urut_alami)
        ok = 0
        for g in gambar:
            img = muat_rgb(g)
            lokasi = face_recognition.face_locations(
                img, number_of_times_to_upsample=args.upsample, model="hog")
            if not lokasi:
                log.append([d.name, g.name, 0, "TIDAK_ADA_WAJAH"])
                continue
            # Jika ada beberapa wajah (orang di latar), ambil yang terbesar.
            luas = [(b - t) * (r - l) for (t, r, b, l) in lokasi]
            idx = int(np.argmax(luas))
            vec = face_recognition.face_encodings(img, known_face_locations=[lokasi[idx]])[0]
            emb.append(vec)
            labels.append(d.name)
            groups.append(grup)
            files.append(f"{d.name}/{g.name}")
            ok += 1
            log.append([d.name, g.name, len(lokasi), "OK" if len(lokasi) == 1 else "OK_MULTI_WAJAH"])
        print(f"{d.name}: {ok}/{len(gambar)} gambar berhasil")

    np.savez(out / "embeddings.npz", emb=np.array(emb), labels=np.array(labels),
             groups=np.array(groups), files=np.array(files))
    with open(out / "log_ekstraksi.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["folder", "file", "jumlah_wajah_terdeteksi", "status"])
        w.writerows(log)

    multi = sum(1 for r in log if r[3] == "OK_MULTI_WAJAH")
    gagal = sum(1 for r in log if r[3] == "TIDAK_ADA_WAJAH")
    print(f"\nTotal embedding: {len(emb)} | multi-wajah: {multi} | gagal: {gagal}")
    print(f"Tersimpan di: {out}")


if __name__ == "__main__":
    main()