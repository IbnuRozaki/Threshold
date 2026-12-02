import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from pairs import (muat_descriptor, beri_label_cahaya, gabung_label, kurangi_near_duplicate,
                   bangun_pasangan, subset_kondisi)
from metrics import far_frr, sweep, cari_eer


def pisah(p):
    return p.loc[p.genuine, "distance"].to_numpy(), p.loc[~p.genuine, "distance"].to_numpy()


def main():
    if not C.DESCRIPTOR_PATH.exists():
        sys.exit(f"File belum ada: {C.DESCRIPTOR_PATH}\n"
                 "Ekstrak dari foto lewat web/extract.html, atau jalankan make_synthetic.py untuk uji pipeline.")
    C.OUTPUT_DIR.mkdir(exist_ok=True)
    df = muat_descriptor(C.DESCRIPTOR_PATH)
    df, t_cahaya = beri_label_cahaya(df, C.AMBANG_CAHAYA)
    if t_cahaya is not None:
        print(f"Cahaya dilabel dari brightness, ambang = {t_cahaya:.1f}")
    try:
        df, kosong = gabung_label(df, C.LABEL_PATH)
    except FileNotFoundError as e:
        sys.exit(str(e))
    if kosong:
        print(f"[PERINGATAN] {len(kosong)} id belum berlabel, dibuang: {kosong[:5]}...")
    if df["id"].nunique() != C.EXPECTED_IDENTITAS:
        print(f"[PERINGATAN] identitas = {df['id'].nunique()}, harapan {C.EXPECTED_IDENTITAS}. Cek struktur folder / label.")
    df = kurangi_near_duplicate(df, C.MAX_FOTO_PER_KONDISI, C.SEED)
    print(df.groupby(["grup", "cahaya"])["id"].agg(gambar="size", siswa="nunique").to_string())
    pairs = bangun_pasangan(df, C.MAX_IMPOSTOR, C.SEED, max_gambar=C.MAX_GAMBAR)
    gen, imp = pisah(pairs)
    print(f"Gambar: {len(df)} | siswa: {df['id'].nunique()} | genuine: {len(gen)} | impostor: {len(imp)}")

    kandidat = sweep(gen, imp, C.KANDIDAT_THRESHOLD)
    kandidat.to_csv(C.OUTPUT_DIR / "far_frr_kandidat.csv", index=False)
    print("\nFAR/FRR pada kandidat threshold:\n", kandidat.round(4).to_string(index=False))

    ts = np.arange(C.SWEEP_MIN, C.SWEEP_MAX + 1e-9, C.SWEEP_STEP)
    kurva = sweep(gen, imp, ts)
    kurva.to_csv(C.OUTPUT_DIR / "far_frr_sweep.csv", index=False)
    t_eer, eer = cari_eer(kurva)
    print(f"\nEER = {eer:.4f} pada threshold = {t_eer:.3f}")

    plt.figure(figsize=(7, 4.5))
    plt.plot(kurva.threshold, kurva.FAR * 100, label="FAR")
    plt.plot(kurva.threshold, kurva.FRR * 100, label="FRR")
    plt.axvline(t_eer, ls="--", c="gray", label=f"EER {eer*100:.2f}% @ {t_eer:.3f}")
    plt.axvspan(*C.LITERATUR_RANGE, alpha=0.1, label="Rentang literatur")
    plt.xlabel("Threshold Euclidean Distance"); plt.ylabel("Error (%)")
    plt.title("Kurva FAR vs FRR"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(C.OUTPUT_DIR / "kurva_far_frr.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.hist(gen, bins=50, alpha=0.6, density=True, label="Genuine")
    plt.hist(imp, bins=50, alpha=0.6, density=True, label="Impostor")
    plt.axvline(t_eer, ls="--", c="k", label="Threshold EER")
    plt.xlabel("Euclidean Distance"); plt.ylabel("Densitas")
    plt.title("Distribusi jarak genuine vs impostor"); plt.legend(); plt.tight_layout()
    plt.savefig(C.OUTPUT_DIR / "distribusi_jarak.png", dpi=150); plt.close()

    baris = []
    subset = [(f"grup={gr}", subset_kondisi(pairs, "grup", gr)) for gr in C.GRUP_URUT]
    subset += [(f"cahaya={ch}", subset_kondisi(pairs, "cahaya", ch)) for ch in C.CAHAYA_URUT]
    subset += [(f"{gr} | {ch}", subset_kondisi(subset_kondisi(pairs, "grup", gr), "cahaya", ch))
               for gr in C.GRUP_URUT for ch in C.CAHAYA_URUT]
    for nama, sub_p in subset:
        g, i = pisah(sub_p)
        if len(g) == 0 or len(i) == 0:
            continue
        t_k, e_k = cari_eer(sweep(g, i, ts))
        far_g, frr_g = far_frr(g, i, t_eer)
        baris.append({"kondisi": nama, "n_genuine": len(g), "n_impostor": len(i),
                      "threshold_EER": t_k, "EER": e_k,
                      f"FAR@{t_eer:.3f}": far_g, f"FRR@{t_eer:.3f}": frr_g})
    kond = pd.DataFrame(baris)
    kond.to_csv(C.OUTPUT_DIR / "analisis_kondisi.csv", index=False)
    print("\nAnalisis per kondisi:\n", kond.round(4).to_string(index=False))

    lo, hi = C.LITERATUR_RANGE
    dalam = lo <= t_eer <= hi
    print("\n=== KESIMPULAN ===")
    print(f"Threshold rekomendasi (EER): {t_eer:.3f}  (EER {eer*100:.2f}%)")
    print(f"Terhadap literatur {lo}-{hi}: {'DALAM rentang' if dalam else 'DI LUAR rentang'}")
    if len(kond):
        print(f"Selisih threshold optimal antar kondisi: {kond.threshold_EER.max() - kond.threshold_EER.min():.3f}")


if __name__ == "__main__":
    main()
