import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def pasangan(emb, labels, groups, hanya_grup=None):
    gen, imp = [], []
    for i, j in combinations(range(len(emb)), 2):
        if hanya_grup and not (groups[i] == hanya_grup and groups[j] == hanya_grup):
            continue
        d = float(np.linalg.norm(emb[i] - emb[j]))
        (gen if labels[i] == labels[j] else imp).append(d)
    return np.array(gen), np.array(imp)


def sweep(gen, imp, thr):
    far = np.array([(imp < t).mean() for t in thr]) if len(imp) else np.full(len(thr), np.nan)
    frr = np.array([(gen >= t).mean() for t in thr]) if len(gen) else np.full(len(thr), np.nan)
    return far, frr


def cari_eer(thr, far, frr):
    if np.isnan(far).any() or np.isnan(frr).any():
        return None, None
    selisih = far - frr  # FAR naik, FRR turun terhadap threshold
    idx = np.where(np.diff(np.sign(selisih)) != 0)[0]
    if len(idx) == 0:
        k = int(np.argmin(np.abs(selisih)))
        return thr[k], (far[k] + frr[k]) / 2
    k = idx[0]
    t0, t1 = thr[k], thr[k + 1]
    s0, s1 = selisih[k], selisih[k + 1]
    t = t0 if s1 == s0 else t0 + (t1 - t0) * (-s0) / (s1 - s0)
    eer = np.interp(t, thr, (far + frr) / 2)
    return float(t), float(eer)


def simpan_csv(path, thr, far, frr):
    with open(path, "w", encoding="utf-8") as f:
        f.write("threshold,FAR,FRR\n")
        for t, a, r in zip(thr, far, frr):
            f.write(f"{t:.2f},{a:.6f},{r:.6f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=r"output/data_wajah_ti/embeddings.npz")
    ap.add_argument("--output", default=r"output/data_wajah_ti")
    ap.add_argument("--tmin", type=float, default=0.30)
    ap.add_argument("--tmax", type=float, default=1.00)
    ap.add_argument("--step", type=float, default=0.01)
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(args.input, allow_pickle=True)
    emb, labels, groups = d["emb"], d["labels"], d["groups"]
    thr = np.round(np.arange(args.tmin, args.tmax + args.step / 2, args.step), 4)

    baris = []
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for nama, g in [("semua", None), ("LK", "LK"), ("HJ", "HJ")]:
        gen, imp = pasangan(emb, labels, groups, g)
        far, frr = sweep(gen, imp, thr)
        simpan_csv(out / f"far_frr_{nama}.csv", thr, far, frr)
        t_eer, eer = cari_eer(thr, far, frr)
        baris.append(f"[{nama}] genuine={len(gen)} impostor={len(imp)}")
        if len(gen) and len(imp):
            baris.append(f"   jarak genuine rata-rata={gen.mean():.3f} (maks {gen.max():.3f}) | "
                         f"impostor rata-rata={imp.mean():.3f} (min {imp.min():.3f})")
            k06 = int(np.argmin(np.abs(thr - 0.6)))
            baris.append(f"   pada threshold {thr[k06]:.2f}: FAR={far[k06]:.4f} FRR={frr[k06]:.4f}")
            if t_eer is not None:
                baris.append(f"   EER ~ {eer*100:.2f}% pada threshold ~ {t_eer:.3f}")
        else:
            baris.append("   (data tidak cukup untuk kelompok ini)")
        baris.append("")
        if len(gen) and len(imp):
            ax[0].plot(thr, far, label=f"FAR {nama}")
            ax[1].plot(thr, frr, label=f"FRR {nama}")

    ax[0].set(title="FAR vs threshold", xlabel="threshold (Euclidean)", ylabel="FAR")
    ax[1].set(title="FRR vs threshold", xlabel="threshold (Euclidean)", ylabel="FRR")
    for a in ax:
        a.grid(alpha=.3); a.legend()
    plt.tight_layout()
    plt.savefig(out / "kurva_far_frr.png", dpi=150)

    baris.append("CATATAN: hanya beberapa orang & satu sesi per orang -> hasil eksploratif, "
                 "bukan dasar tunggal threshold final.")
    teks = "\n".join(baris)
    (out / "ringkasan.txt").write_text(teks, encoding="utf-8")
    print(teks)
    print(f"\nTersimpan di: {out}")


if __name__ == "__main__":
    main()